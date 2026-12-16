#!/bin/bash

set -e

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

NPROC="${NPROC:-1}"
TAG=d14full_opt
SFT_TAG=d14full_opt_r01
OUT="$NANOCHAT_BASE_DIR/results"

mkdir -p "$NANOCHAT_BASE_DIR" "$OUT"

# 1. Environment
uv sync --frozen --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -m"
    SEP=""
fi

# 2. Data preparation
python -m scripts.prepare_data --config configs/data/regmix.json --num-workers 7
python -m scripts.prepare_data --config configs/data/d12_m16.json --num-workers 7
python -m scripts.prepare_data --config configs/data/sft_extra.json --num-workers 7

# 3. Tokenizer
python -m scripts.tok_train

# 4. Pretraining
$LAUNCH scripts.base_train $SEP \
    --depth=14 \
    --num-iterations=4936 \
    --batch-size=512 \
    --mixture="fineweb:0,finemath16:0.7,codeparrot:0.3" \
    --device-batch-size=8 \
    --model-tag=$TAG

# 5. Supervised fine-tuning
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:0.5" \
    --device-batch-size=8 \
    --val-every=0

# 6. Evaluation
$LAUNCH scripts.evaluate $SEP \
    --model sft:$SFT_TAG \
    --output "$OUT/${SFT_TAG}.json" \
    --save-outputs "$OUT/${SFT_TAG}_outputs.jsonl"

# 7. Packaging
python -m scripts.make_submission \
    --model sft:$SFT_TAG \
    --runner runs/experiment.sh \
    --out "$NANOCHAT_BASE_DIR/submission"
