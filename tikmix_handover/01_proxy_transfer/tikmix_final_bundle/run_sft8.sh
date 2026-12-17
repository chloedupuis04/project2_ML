#!/bin/bash
# Run from the repo root; existing final_v1 results are read-only.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
BUNDLE="$PWD/tikmix_final_bundle"
mapfile -t IDS < "$BUNDLE/manifest.tsv"
[[ ${#IDS[@]} -eq 19 && "${IDS[0]}" = 2d_free_init && "${IDS[4]}" = 2d_guard_mean && "${IDS[18]}" = 3d_original_static ]] || { echo 'Unexpected original manifest'; exit 1; }
IDS+=(2d_free_matched_static)
idx="${SLURM_ARRAY_TASK_ID:-${1:-}}"
[[ "$idx" =~ ^[0-9]+$ ]] && (( idx < ${#IDS[@]} )) || { echo 'Invalid index'; exit 1; }
ID="${IDS[$idx]}"
CFG="$BUNDLE/configs/$ID.json"
OLD="results/tikmix/final_v1/$ID"
OUT="results/tikmix/final_sft8/$ID"
SFT_TAG="d8_tikmix_sft8_$ID"
BASE_TAG="d8_tikmix_final_v1_$ID"
if [[ "$idx" = 4 || "$idx" = 19 ]]; then BASE_TAG="$SFT_TAG"; fi
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$BASE_TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$SFT_TAG"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
source .venv/bin/activate
[[ -f "$CFG" && -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo 'Missing config or tokenizer'; exit 1; }
if [[ -e "$OUT/mixture.json" ]]; then cmp "$CFG" "$OUT/mixture.json"; else cp "$CFG" "$OUT/mixture.json"; fi
git rev-parse HEAD > "$OUT/git_commit.txt"
if [[ "$idx" = 4 || "$idx" = 19 ]]; then
    if [[ ! -f "$OUT/base.done" ]]; then
        [[ ! -e "$BASE" ]] || { echo "Existing unconfirmed base: $BASE"; exit 1; }
        python -m scripts.base_train_tikmix \
            --device-type cuda --depth 8 --max-seq-len 1024 --window-pattern L \
            --num-iterations 1908 --batch-size 256 --device-batch-size 32 \
            --mixture "$CFG" --model-tag "$BASE_TAG" --run dummy \
            --save-every 1908 --eval-every 250
        touch "$OUT/base.done"
    fi
else
    [[ -f "$OLD/base.done" && -f "$OLD/mixture.json" ]] || { echo "Missing confirmed original base: $OLD"; exit 1; }
    cmp "$CFG" "$OLD/mixture.json"
fi
for f in model_001908.pt meta_001908.json optim_001908_rank0.pt; do
    [[ -s "$BASE/$f" ]] || { echo "Missing $BASE/$f"; exit 1; }
done
cp "$BASE/meta_001908.json" "$OUT/base_meta.json"
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Existing unconfirmed SFT: $SFT"; exit 1; }
    python -m scripts.chat_sft \
        --model-tag "$BASE_TAG" --output-tag "$SFT_TAG" \
        --mixture 'gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0' \
        --batch-size 256 --num-iterations 85 --device-batch-size 32 \
        --val-every 0 --save-every 85 --run dummy
    touch "$OUT/sft.done"
fi
python - "$SFT" "$OUT" <<'PY'
from pathlib import Path
import json,sys,shutil
sft,out=map(Path,sys.argv[1:]); files=sorted(sft.glob('meta_*.json'))
assert files, 'Missing SFT metadata'
m=json.loads(files[-1].read_text()); assert m['user_config']['mixture']=='gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0', 'Unexpected SFT recipe'
assert (sft/f"model_{m['step']:06d}.pt").is_file(), 'Missing SFT weights'
shutil.copyfile(files[-1],out/'sft_meta.json')
print('Actual SFT steps:',m['step'])
PY
if [[ -s "$OUT/eval.json" ]]; then
    python - "$OUT/eval.json" <<'PY'
import sys,json
assert 'final_score' in json.load(open(sys.argv[1]))['summary']
PY
else
    python -m scripts.evaluate --model "sft:$SFT_TAG" --output "$OUT/eval.json"
fi
echo "Completed $ID (SFT8)"
