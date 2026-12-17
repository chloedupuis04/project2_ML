#!/bin/bash
# Submit from repository root; one GPU, one native d14 training lineage.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
# Explicit seed via job array; single-job calls can pass seed 42 or 123.
case "${SLURM_ARRAY_TASK_ID:-${1:-0}}" in
    0|42) SEED=42 ;;
    1|123) SEED=123 ;;
    *) echo 'Use array ID 0 or 1 (seed 42 or 123)'; exit 2 ;;
esac
TAG="d14_tikmix_native_final_seed${SEED}"
OUT="$PWD/results/tikmix/d14_native_final/seed${SEED}"
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
RECIPE='gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0'
mkdir -p "$OUT"
# Never run two jobs against the same model directory.
exec 9>"$OUT/run.lock"
flock -n 9 || { echo 'Another native d14 job is using this directory'; exit 1; }
exec > >(tee -a "$OUT/run.log") 2>&1
source .venv/bin/activate
[[ "$NANOCHAT_BASE_DIR" = /scratch/"$USER"/* && -d "$NANOCHAT_BASE_DIR/data" && -s "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo 'Missing prepared scratch data/tokenizer'; exit 1; }
COMMIT=$(git rev-parse HEAD)
if [[ -f "$OUT/git_commit.txt" ]]; then
    [[ "$(cat "$OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Git commit changed; use original commit for resume'; exit 1; }
else
    [[ ! -e "$BASE" && ! -e "$SFT" ]] || { echo 'Existing model directory without native run metadata; inspect'; exit 1; }
    printf '%s\n' "$COMMIT" > "$OUT/git_commit.txt"
fi
git status --short > "$OUT/git_status.txt"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
printf '%s\n' "$SEED" > "$OUT/seed.txt"
echo "Training seed $SEED; fixed analysis seed 1729; $TAG"
df -h "$NANOCHAT_BASE_DIR"
# This is shared free space only, not a personal quota guarantee.
[[ $(df -Pk "$NANOCHAT_BASE_DIR" | awk 'END{print $4}') -ge $((40*1024*1024)) ]] || { echo 'Less than 40 GiB free on scratch'; exit 1; }
python - <<'PY'
import torch,scipy
from nanochat.dataset import list_parquet_files
from tikmix_d14_native_final.influence import estimate
from nanochat.dataloader_tikmix import pure_loader
assert torch.cuda.is_available()
for n in ('finemath','codeparrot'):
    for s in ('train','val'):
        assert list_parquet_files(n,s), f'Missing {n}/{s}'
print('GPU:',torch.cuda.get_device_name(0))
PY
PLAN=(python -m tikmix_d14_native_final.plan)
TRAIN=(python -m tikmix_d14_native_final.base_train_native)
CFG="$OUT/schedule_000000.json"
[[ -s "$CFG" ]] || "${PLAN[@]}" init "$CFG"
# No --init-from in training. It is used ONLY by read-only influence analysis.
COMMON=(--device-type cuda --depth 14 --max-seq-len 1024 --window-pattern L --num-iterations 4936 --batch-size 512 --device-batch-size 16 --run dummy)
# Each attempt is stored separately, including partial compute accounting on failure.
analyze() {
    local method="$1" damping="$2" dest="$3" attempt
    [[ ! -s "$dest" ]] || return 0
    mkdir -p "$OUT/attempts"
    attempt=$(mktemp -d "$OUT/attempts/${STEP}_${method}_lambda${damping}.XXXXXX")
    printf '%s\n' "$(date -Is) $method lambda=$damping" > "$attempt/started.txt"
    if "${TRAIN[@]}" "${COMMON[@]}" --seed 1729 --data-seed 1729 \
        --mixture "$PRIOR" --init-from "$TAG:$END" \
        --influence-output "$attempt/report.json" --influence-method "$method" \
        --influence-targets finemath,codeparrot --influence-batch-size 1 \
        --influence-batches 512 --influence-curvature-batches 32 \
        --influence-damping "$damping" --influence-cg-steps 30 --influence-tol 0.05; then
        cp "$attempt/report.json" "$dest.tmp"; mv "$dest.tmp" "$dest"
        touch "$attempt/success.done"
    else
        touch "$attempt/failed.done"
        echo "Analysis failed at $END ($method, lambda=$damping). No silent fallback. Check $attempt and run.log."
        return 1
    fi
}
START=0
for END in 494 2471 3459 4936; do
    printf -v STEP '%06d' "$END"
    META="$BASE/meta_${STEP}.json"
    MODEL="$BASE/model_${STEP}.pt"
    OPTIM="$BASE/optim_${STEP}_rank0.pt"
    MARK="$OUT/stage_${STEP}.done"
    echo "=== Phase $START -> $END, config $CFG ==="
    if [[ ! -f "$MARK" ]]; then
        # A partial checkpoint must be inspected, not blindly overwritten.
        if [[ -e "$META" || -e "$MODEL" || -e "$OPTIM" ]]; then
            echo "Unconfirmed checkpoint at $END: inspect $BASE before restarting"; exit 1
        fi
        RESUME=()
        if (( START > 0 )); then RESUME=(--resume-from-step "$START"); fi
        "${TRAIN[@]}" "${COMMON[@]}" --mixture "$CFG" --model-tag "$TAG" \
            --seed "$SEED" --data-seed "$SEED" --stop-at-step "$END" --save-every -1 --eval-every 500 "${RESUME[@]}"
        for F in "$META" "$MODEL" "$OPTIM"; do [[ -s "$F" ]] || { echo "Missing $F"; exit 1; }; done
        "${PLAN[@]}" validate "$META" "$CFG" "$END" "$SEED"
        cp "$META" "$OUT/meta_${STEP}.json"
        touch "$MARK"
    fi
    for F in "$META" "$MODEL" "$OPTIM"; do [[ -s "$F" ]] || { echo "Missing $F"; exit 1; }; done
    "${PLAN[@]}" validate "$META" "$CFG" "$END" "$SEED"
    if (( END < 4936 )); then
        REPORT="$OUT/influence_${STEP}.json"
        NEXT="$OUT/schedule_${STEP}.json"
        DIAG="$OUT/decision_${STEP}.json"
        PRIOR=$("${PLAN[@]}" prior "$CFG" "$END")
        echo "=== Live d14 analysis at $END, prior $PRIOR ==="
        if (( END == 494 )); then
            analyze alignment 5 "$OUT/influence_${STEP}_alignment.json"
            analyze hessian 10 "$OUT/influence_${STEP}_lambda10.json"
        fi
        analyze hessian 5 "$REPORT"
        if (( END == 494 )); then
            "${PLAN[@]}" compare "$OUT/influence_${STEP}_alignment.json" \
                "$OUT/influence_${STEP}_lambda10.json" "$REPORT" "$OUT/damping_comparison.json"
        fi
        # Deterministic and atomic: safe to regenerate an untrained phase decision.
        "${PLAN[@]}" update "$CFG" "$REPORT" "$END" "$NEXT" "$DIAG"
        CFG="$NEXT"
    fi
    START="$END"
done
cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
DATA_FLOPS=$("${PLAN[@]}" summary "$OUT" "$CFG")
echo "Estimated completed influence operations C_data (including diagnostics and recorded failed attempts): $DATA_FLOPS"
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Existing unconfirmed SFT: $SFT; inspect before retrying"; exit 1; }
    python -m scripts.chat_sft --device-type cuda --model-tag "$TAG" --output-tag "$TAG" \
        --mixture "$RECIPE" --num-iterations 85 --batch-size 512 --device-batch-size 16 \
        --val-every 0 --save-every 85 --run dummy
    touch "$OUT/sft.done"
fi
python - "$SFT" "$OUT" "$RECIPE" <<'PY'
import sys,json,shutil
from pathlib import Path
sft,out=map(Path,sys.argv[1:3]); files=sorted(sft.glob('meta_*.json'))
assert files, 'Missing SFT metadata'
m=json.loads(files[-1].read_text()); assert m['user_config']['mixture']==sys.argv[3] and m['batch_size']==512
assert m['compute_ledger']['train_flops']<=3e18
assert (sft/f"model_{m['step']:06d}.pt").stat().st_size>0
shutil.copyfile(files[-1],out/'sft_meta.json')
print('Actual SFT steps:',m['step'])
PY
if [[ ! -s "$OUT/eval.json" ]]; then
    python -m scripts.evaluate --model "sft:$TAG" --data-flops "$DATA_FLOPS" \
        --output "$OUT/eval.json" --save-outputs "$OUT/eval_outputs.jsonl"
fi
python - "$OUT/eval.json" <<'PY'
import sys,json
m=json.load(open(sys.argv[1])); assert m['budget']['total_flops']<=3e18
print('Official final score:',m['summary']['final_score'])
PY
echo "Completed $TAG"
