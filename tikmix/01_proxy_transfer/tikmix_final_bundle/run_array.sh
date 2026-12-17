#!/bin/bash
# Submit from repo root, after placing tikmix_final_bundle there.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
BUNDLE="$PWD/tikmix_final_bundle"
mapfile -t IDS < "$BUNDLE/manifest.tsv"
idx="${SLURM_ARRAY_TASK_ID:-${1:-}}"
[[ "$idx" =~ ^[0-9]+$ ]] && (( idx < ${#IDS[@]} )) || { echo 'Invalid array index'; exit 1; }
ID="${IDS[$idx]}"
TAG="d8_tikmix_final_v1_${ID}"
OUT="results/tikmix/final_v1/$ID"
CFG="$BUNDLE/configs/$ID.json"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
source .venv/bin/activate
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
[[ -f "$CFG" ]] || { echo "Missing $CFG"; exit 1; }
[[ -d "$NANOCHAT_BASE_DIR/data" && -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo 'Missing prepared data/tokenizer'; exit 1; }
# This checks filesystem capacity, NOT the user's quota. Check quota before submission.
free_kb=$(df -Pk "$NANOCHAT_BASE_DIR" | awk 'END{print $4}')
(( free_kb >= 5*1024*1024 )) || { echo 'Less than 5 GiB free on filesystem'; exit 1; }
python - "$CFG" <<'PY'
import sys,json,torch
from nanochat.dataset import list_parquet_files
assert torch.cuda.is_available(), 'No GPU allocated'
c=json.load(open(sys.argv[1])); names=set(c['validation_sources'])
for p in c['schedule']:
    names.update(n for n,w in p['sources'].items() if w>0)
for n in names:
    for split in ('train','val'):
        assert list_parquet_files(n,split),f'Missing {n}/{split}'
PY
# Refuse overwrites or accidental reuse with a different curriculum.
if [[ -e "$OUT/mixture.json" ]]; then
    cmp "$CFG" "$OUT/mixture.json" || { echo 'Mixture has changed; use a new tag'; exit 1; }
else
    cp "$CFG" "$OUT/mixture.json"
fi
if [[ -s "$OUT/eval.json" ]]; then
    python - "$OUT/eval.json" <<'PY'
import json,sys
assert 'final_score' in json.load(open(sys.argv[1]))['summary']
PY
    echo 'Evaluation already complete'; exit 0
fi
if [[ ! -f "$OUT/base.done" ]]; then
    [[ ! -e "$BASE" ]] || { echo "Existing unconfirmed base checkpoint: $BASE. Inspect it before retrying."; exit 1; }
    python -m scripts.base_train_tikmix \
        --device-type cuda --depth 8 --max-seq-len 1024 --window-pattern L \
        --num-iterations 1908 --batch-size 256 --device-batch-size 32 \
        --mixture "$CFG" --model-tag "$TAG" --run dummy \
        --save-every 1908 --eval-every 250
    touch "$OUT/base.done"
fi
# Keep the base optimizer: SFT uses it by default.
for f in model_001908.pt meta_001908.json optim_001908_rank0.pt; do
    [[ -s "$BASE/$f" ]] || { echo "Missing checkpoint $BASE/$f"; exit 1; }
done
cp "$BASE/meta_001908.json" "$OUT/base_meta.json"
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Existing unconfirmed SFT checkpoint: $SFT. Inspect it before retrying."; exit 1; }
    python -m scripts.chat_sft \
        --model-tag "$TAG" --output-tag "$TAG" \
        --mixture 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0' \
        --batch-size 256 --num-iterations 85 --device-batch-size 32 \
        --val-every 0 --save-every 85 --run dummy
    touch "$OUT/sft.done"
fi
python -m scripts.evaluate --model "sft:$TAG" --output "$OUT/eval.json"
# Save final SFT metadata alongside metrics, without copying model tensors.
python - "$SFT" "$OUT" <<'PY'
from pathlib import Path
import sys,shutil
files=sorted(Path(sys.argv[1]).glob('meta_*.json'))
if files: shutil.copyfile(files[-1],Path(sys.argv[2])/'sft_meta.json')
PY
echo "Completed $ID"
