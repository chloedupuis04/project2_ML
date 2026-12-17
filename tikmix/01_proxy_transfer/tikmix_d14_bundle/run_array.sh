#!/bin/bash
# Submit from repo root. All four models start from scratch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
BUNDLE="$PWD/tikmix_d14_bundle"
mapfile -t IDS < "$BUNDLE/manifest.txt"
idx="${SLURM_ARRAY_TASK_ID:-${1:-}}"
[[ "$idx" =~ ^[0-3]$ && ${#IDS[@]} -eq 4 ]] || { echo 'Expected index 0-3'; exit 1; }
[[ "${IDS[*]}" = "2d_best_static 3d_best_static 2d_sparse_transfer 2d_sparse_matched_static" ]] || { echo "Unexpected d14 manifest"; exit 1; }
ID="${IDS[$idx]}"
TAG="d14_tikmix_final_${ID}"
OUT="results/tikmix/d14_final/$ID"
CFG="$BUNDLE/configs/$ID.json"
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
STEPS=4936
DEVICE_BATCH=16
RECIPE='gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0'
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
source .venv/bin/activate
[[ "$NANOCHAT_BASE_DIR" = /scratch/"$USER"/* && -d "$NANOCHAT_BASE_DIR/data" && -s "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo 'Expected prepared scratch directory'; exit 1; }
[[ -f "$CFG" ]] || { echo "Missing $CFG"; exit 1; }
if [[ -f "$OUT/mixture.json" ]]; then cmp "$CFG" "$OUT/mixture.json"; else cp "$CFG" "$OUT/mixture.json"; fi
COMMIT=$(git rev-parse HEAD)
if [[ -f "$OUT/git_commit.txt" ]]; then [[ "$(cat "$OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Git commit changed; use original commit to resume'; exit 1; }; else printf '%s\n' "$COMMIT" > "$OUT/git_commit.txt"; fi
git status --short > "$OUT/git_status.txt"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
echo "SFT recipe: $RECIPE"
python - "$CFG" <<'PY'
import sys,json,torch
from nanochat.dataset import list_parquet_files
assert torch.cuda.is_available(), 'No GPU allocated'
c=json.load(open(sys.argv[1])); names=set(c['validation_sources'])
for p in c['schedule']: names.update(n for n,w in p['sources'].items() if w>0)
for n in names:
    for split in ('train','val'):
        assert list_parquet_files(n,split), f'Missing {n}/{split}'
print('GPU:',torch.cuda.get_device_name(0))
PY
if [[ -s "$OUT/eval.json" ]]; then
    python - "$OUT/eval.json" <<'PY'
import sys,json
m=json.load(open(sys.argv[1])); assert 'final_score' in m['summary'] and m['budget']['total_flops']<=3e18
PY
    echo 'Evaluation already complete'; exit 0
fi
if [[ ! -f "$OUT/base.done" ]]; then
    RESUME=()
    if [[ -e "$BASE" ]]; then
        [[ "${RESUME_BASE:-0}" = 1 ]] || { echo "Existing unconfirmed base: $BASE; inspect before retrying"; exit 1; }
        for f in model_002468.pt meta_002468.json optim_002468_rank0.pt; do [[ -s "$BASE/$f" ]] || { echo "Missing midpoint $f"; exit 1; }; done
        [[ ! -e "$BASE/model_004936.pt" && ! -e "$BASE/meta_004936.json" && ! -e "$BASE/optim_004936_rank0.pt" ]] || { echo 'Final checkpoint files already exist; inspect before retrying'; exit 1; }
        RESUME=(--resume-from-step 2468)
    fi
    python -m scripts.base_train_tikmix \
        --device-type cuda --depth 14 --max-seq-len 1024 --window-pattern L \
        --num-iterations "$STEPS" --batch-size 512 --device-batch-size "$DEVICE_BATCH" \
        --mixture "$CFG" --model-tag "$TAG" --run dummy \
        --save-every 2468 --eval-every 500 "${RESUME[@]}"
    touch "$OUT/base.done"
fi
for f in model_004936.pt meta_004936.json optim_004936_rank0.pt; do [[ -s "$BASE/$f" ]] || { echo "Missing $BASE/$f"; exit 1; }; done
cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
python - "$OUT/base_meta.json" <<'PY'
import sys,json
m=json.load(open(sys.argv[1])); assert m['step']==4936 and m['model_config']['n_layer']==14 and m['batch_size']==512
# Conservative reserve for 85 SFT steps using the actual checkpoint ledger.
f=m['compute_ledger']['train_flops']; reserve=f*85/4936
assert f+reserve<=3e18, f'Planned training exceeds budget: {f+reserve}'
print('Maximum planned training FLOPs:',f+reserve)
PY
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Existing unconfirmed SFT: $SFT; inspect before retrying"; exit 1; }
    python -m scripts.chat_sft --device-type cuda \
        --model-tag "$TAG" --output-tag "$TAG" --mixture "$RECIPE" \
        --num-iterations 85 --batch-size 512 --device-batch-size "$DEVICE_BATCH" \
        --val-every 0 --save-every 85 --run dummy
    touch "$OUT/sft.done"
fi
python - "$SFT" "$OUT" "$RECIPE" <<'PY'
import sys,json,shutil
from pathlib import Path
sft,out=map(Path,sys.argv[1:3]); files=sorted(sft.glob('meta_*.json'))
assert files, 'No SFT metadata'
m=json.loads(files[-1].read_text()); assert m['user_config']['mixture']==sys.argv[3] and m['batch_size']==512
assert m['compute_ledger']['train_flops']<=3e18, 'Budget exceeded'
assert (sft/f"model_{m['step']:06d}.pt").stat().st_size>0
shutil.copyfile(files[-1],out/'sft_meta.json')
print('Actual SFT steps:',m['step'])
PY
python -m scripts.evaluate --model "sft:$TAG" --output "$OUT/eval.json"
python - "$OUT/eval.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1])); assert m['budget']['total_flops']<=3e18
print('Official final score:',m['summary']['final_score'])
PY
echo "Completed $ID"
