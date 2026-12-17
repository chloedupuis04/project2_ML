#!/bin/bash
# Static 70/30 control, branched from Run A at 494. Submit from repo root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
SEED=42
TAG="d14_tikmix_static_control_seed42"
OUT="$PWD/results/tikmix/d14_native_final/static70_seed42"
SOURCE_OUT="$PWD/results/tikmix/d14_native_final/seed42"
SOURCE_BASE="$NANOCHAT_BASE_DIR/base_checkpoints/d14_tikmix_native_final_seed42"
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
[[ -s "$SOURCE_OUT/git_commit.txt" && "$(cat "$SOURCE_OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Run A commit differs or is missing; use original checkout'; exit 1; }
git diff --quiet HEAD -- tikmix_d14_native_final nanochat scripts || { echo 'Tracked training code differs from HEAD; inspect'; exit 1; }
if [[ -f "$OUT/git_commit.txt" ]]; then
    [[ "$(cat "$OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Git commit changed; use original commit for resume'; exit 1; }
else
    [[ ! -e "$BASE" && ! -e "$SFT" ]] || { echo 'Existing model directory without native run metadata; inspect'; exit 1; }
    printf '%s\n' "$COMMIT" > "$OUT/git_commit.txt"
fi
git status --short > "$OUT/git_status.txt"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
printf '%s\n' "$SEED" > "$OUT/seed.txt"
echo "Static 70/30 control; seed $SEED; $TAG"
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
# Fork A's warmup exactly; do not mutate source metadata or weights.
python - "$SOURCE_OUT" "$SOURCE_BASE" "$OUT" "$BASE" "$TAG" <<'PYBRANCH'
import sys, shutil
from pathlib import Path
from tikmix_d14_native_final import plan
source_out, source_base, out, base = map(Path,sys.argv[1:5])
tag=sys.argv[5]
names=['model_000494.pt','optim_000494_rank0.pt','meta_000494.json']
ready=out/'stage_000494.done'
cfg=plan.init()
if ready.exists():
    assert all((base/n).is_file() and (base/n).stat().st_size>0 for n in names)
    plan.validate_meta(plan.read(base/names[2]),plan.read(out/'schedule_000000.json'),494,42)
else:
    assert not base.exists(), f'Unconfirmed branch directory {base}; inspect before retrying'
    assert (source_out/'stage_000494.done').is_file(), 'Run A warmup not confirmed'
    assert all((source_base/n).is_file() and (source_base/n).stat().st_size>0 for n in names), 'Source checkpoint missing'
    meta=plan.read(source_base/names[2])
    assert meta==plan.read(source_out/'meta_000494.json')
    assert meta['user_config']['model_tag']=='d14_tikmix_native_final_seed42'
    plan.validate_meta(meta,cfg,494,42)
    tmp=base.with_name(base.name+'.branch_tmp')
    tmp.mkdir(parents=False,exist_ok=False)
    for n in names[:2]: shutil.copyfile(source_base/n,tmp/n)
    shutil.copyfile(source_base/names[2],out/'source_meta_000494.json')
    meta['user_config']['model_tag']=tag
    plan.write(tmp/names[2],meta)
    plan.validate_meta(meta,cfg,494,42)
    plan.write(out/'schedule_000000.json',cfg)
    plan.write(out/'meta_000494.json',meta)
    plan.write(out/'branch_provenance.json',{'source_model_tag':'d14_tikmix_native_final_seed42','source_step':494,'new_model_tag':tag,'source_git_commit':(source_out/'git_commit.txt').read_text().strip(),'inherited_training_flops':meta['compute_ledger']['train_flops'],'metadata_change':'Only user_config.model_tag renamed; original metadata preserved','note':'Warmup included in training budget; no influence analysis used to choose static mixture.'})
    tmp.rename(base)
    ready.touch()
print('Shared warmup verified; constant 70/30 schedule')
PYBRANCH
COMMON=(--device-type cuda --depth 14 --max-seq-len 1024 --window-pattern L --num-iterations 4936 --batch-size 512 --device-batch-size 16 --run dummy)
START=494
for END in 2471 3459 4936; do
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
    START="$END"
done
cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
DATA_FLOPS=0
cp "$CFG" "$OUT/mixture.json"
python - "$OUT" <<'PYSUM'
import sys
from pathlib import Path
from tikmix_d14_native_final import plan
out=Path(sys.argv[1])
plan.write(out/'summary.json',{'scheduled_average':{'finemath':0.7,'codeparrot':0.3},'data_flops_estimate':0,'boundaries':list(plan.BOUNDARIES),'sft_recipe':plan.RECIPE,'note':'Fixed static control, shared warmup counts toward training compute; no influence computation used.'})
PYSUM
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
