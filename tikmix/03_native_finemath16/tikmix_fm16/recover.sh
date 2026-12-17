#!/usr/bin/env bash
# Usage: sbatch ... tikmix_fm16/run.sh warmup|A|B|C|static
set -euo pipefail
export USER="${USER:-$(id -un)}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${FM16_BASE:-/scratch/$USER/nanochat_tikmix_fm16}"
MODE="${1:?Specify warmup, A, B, C or static}"
case "$MODE" in
    A) RUN=A; SEED=42 ;;
    B) RUN=B; SEED=123 ;;
    C) RUN=C; SEED=42 ;;
    static) RUN=static; SEED=42 ;;
    *) echo "Unknown run: $MODE"; exit 2 ;;
esac
ROOT="$PWD/results/tikmix/d14_fm16"
TAG="d14_fm16_$RUN"
OUT="$ROOT/$RUN"
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
RECIPE='gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:0'
[[ -f "$ROOT/prepared.done" ]] || { echo "Dataset preparation incomplete"; exit 1; }
COMMIT=$(git rev-parse HEAD)
[[ "$(cat "$ROOT/prepared.git")" = "$COMMIT" ]] || { echo "Commit changed since preparation"; exit 1; }
git diff --quiet HEAD -- scripts nanochat tikmix_fm16 || { echo "Tracked training code changed"; exit 1; }
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || { echo "Run $RUN already active"; exit 1; }
exec > >(tee -a "$OUT/run.log") 2>&1
if [[ -f "$OUT/completed.done" ]]; then echo "Already completed $RUN"; exit 0; fi
if [[ -f "$OUT/git_commit.txt" ]]; then
    [[ "$(cat "$OUT/git_commit.txt")" = "$COMMIT" ]] || { echo "Commit changed; cannot resume"; exit 1; }
else
    [[ ! -e "$BASE" && ! -e "$SFT" ]] || { echo "Unconfirmed existing checkpoint directory"; exit 1; }
    printf '%s\n' "$COMMIT" > "$OUT/git_commit.txt"
fi
git status --short > "$OUT/git_status.txt"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
printf '%s\n' "$SEED" > "$OUT/seed.txt"
df -h "$NANOCHAT_BASE_DIR"
python - <<'PY'
import torch, scipy
from nanochat.dataset import list_parquet_files
from tikmix_fm16.influence import estimate
assert torch.cuda.is_available()
for name in ("finemath16","codeparrot"):
    assert all(list_parquet_files(name,s) for s in ("train","val"))
print("GPU:",torch.cuda.get_device_name(0))
PY

PLAN=(python -m tikmix_fm16.plan)
TRAIN=(python -m tikmix_fm16.base_train_native)
COMMON=(--device-type cuda --depth 14 --max-seq-len 1024 --window-pattern L
        --num-iterations 4936 --batch-size 512 --device-batch-size 8 --run dummy)
CFG="$OUT/schedule_000000.json"
[[ -f "$OUT/stage_002471.done" ]] || { echo "No confirmed step 2471"; exit 1; }
if [[ "$RUN" != static ]]; then
    CFG="$OUT/schedule_002471.json"
fi
[[ -s "$CFG" ]] || exit 1

train_phase() {
    local start="$1" end="$2" phase="$3" step meta model optim mark
    printf -v step '%06d' "$end"
    meta="$BASE/meta_${step}.json"
    model="$BASE/model_${step}.pt"
    optim="$BASE/optim_${step}_rank0.pt"
    mark="$OUT/stage_${step}.done"
    if [[ ! -f "$mark" ]]; then
        [[ ! -e "$meta" && ! -e "$model" && ! -e "$optim" ]] || {
            echo "Unconfirmed checkpoint at $end; inspect before restarting"; exit 1; }
        local resume=()
        if (( start > 0 )); then resume=(--resume-from-step "$start"); fi
        "${TRAIN[@]}" "${COMMON[@]}" --mixture "$phase" --model-tag "$TAG" \
            --seed "$SEED" --stop-at-step "$end" --save-every -1 --eval-every 500 "${resume[@]}"
        for file in "$meta" "$model" "$optim"; do [[ -s "$file" ]] || exit 1; done
        "${PLAN[@]}" validate "$meta" "$phase" "$end" "$SEED" "$TAG"
        cp "$meta" "$OUT/meta_${step}.json"
        touch "$mark"
    fi
    for file in "$meta" "$model" "$optim"; do [[ -s "$file" ]] || exit 1; done
    "${PLAN[@]}" validate "$meta" "$phase" "$end" "$SEED" "$TAG"
}

analyze() {
    local end="$1" phase="$2" step report prior attempt
    printf -v step '%06d' "$end"
    report="$OUT/influence_${step}.json"
    [[ ! -s "$report" ]] || return 0
    prior=$("${PLAN[@]}" prior "$phase" "$end")
    mkdir -p "$OUT/attempts"
    attempt=$(mktemp -d "$OUT/attempts/${step}_hessian_lambda5.XXXXXX")
    if "${TRAIN[@]}" "${COMMON[@]}" --seed 1729 \
        --mixture "$prior" --init-from "$TAG:$end" \
        --influence-output "$attempt/report.json" --influence-method hessian \
        --influence-targets finemath16,codeparrot --influence-batch-size 1 \
        --influence-batches 512 --influence-curvature-batches 32 \
        --influence-damping 5 --influence-cg-steps 30 --influence-tol 0.05; then
        cp "$attempt/report.json" "$report.tmp"; mv "$report.tmp" "$report"
        touch "$attempt/success.done"
    else
        touch "$attempt/failed.done"
        echo "Influence failed at $end; no automatic substitution."
        return 1
    fi
}

if [[ -f "$OUT/stage_004936.done" ]]; then
    [[ "$RUN" = static ]] || CFG="$OUT/schedule_003459.json"
    train_phase 3459 4936 "$CFG"
else
    start=2471
    for end in 3459 4936; do
        train_phase "$start" "$end" "$CFG"
        if (( end < 4936 )) && [[ "$RUN" != static ]]; then
            printf -v step '%06d' "$end"
            analyze "$end" "$CFG"
            next="$OUT/schedule_${step}.json"
            free=()
            [[ "$RUN" != C ]] || free=(--free)
            "${PLAN[@]}" update "$CFG" "$OUT/influence_${step}.json" "$end" \
                "$next" "$OUT/decision_${step}.json" "${free[@]}"
            CFG="$next"
        fi
        printf -v prev '%06d' "$start"
        # A newer validated checkpoint now exists. Keep all metadata.
        rm -f -- "$BASE/model_${prev}.pt" "$BASE/optim_${prev}_rank0.pt"
        echo "Pruned superseded checkpoint $start after validating $end"
        start="$end"
    done
fi

cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
static_opt=()
[[ "$RUN" != static ]] || static_opt=(--static)
DATA_FLOPS=$("${PLAN[@]}" summary "$OUT" "$CFG" "${static_opt[@]}")
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Unconfirmed existing SFT: $SFT"; exit 1; }
    python -m scripts.chat_sft --device-type cuda --source base \
        --model-tag "$TAG" --model-step 4936 --output-tag "$TAG" \
        --mixture "$RECIPE" --num-iterations 16 --batch-size 512 \
        --device-batch-size 8 --load-optimizer 1 --val-every 0 \
        --save-every 16 --run dummy
    touch "$OUT/sft.done"
fi
python - "$SFT" "$OUT" "$RECIPE" <<'PY'
import sys,json,shutil
from pathlib import Path
sft,out=map(Path,sys.argv[1:3])
p=sft/"meta_000016.json"
m=json.loads(p.read_text())
assert m["step"]==16 and m["batch_size"]==512 and m["device_batch_size"]==8
assert m["user_config"]["mixture"]==sys.argv[3] and m["user_config"]["num_iterations"]==16
assert m["compute_ledger"]["train_flops"]<=3e18
assert (sft/"model_000016.pt").stat().st_size>0
shutil.copyfile(p,out/"sft_meta.json")
PY
if [[ ! -s "$OUT/eval.json" || ! -s "$OUT/eval_outputs.jsonl" ]]; then
    python -m scripts.evaluate --model "sft:$TAG" --data-flops "$DATA_FLOPS" \
        --output "$OUT/eval.json" --save-outputs "$OUT/eval_outputs.jsonl"
fi
python - "$OUT/eval.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
assert d["budget"]["total_flops"]<=3e18 and d["budget"]["within_budget"]
assert d["summary"]["num_problems"]==638
print("Official final score:",d["summary"]["final_score"])
PY
touch "$OUT/completed.done"
