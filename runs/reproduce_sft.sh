#!/bin/bash

#SBATCH --job-name=repro_sft
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=logs/reproduction/sft-%j.log

set -e

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat_repro_5343483"

source .venv/bin/activate

TAG=d14full_opt
OUT="$NANOCHAT_BASE_DIR/results"

for ID in r02 r03; do

    SFT_TAG="${TAG}_${ID}"

    python -m scripts.chat_sft \
        --model-tag=$TAG \
        --output-tag=$SFT_TAG \
        --mixture="gsm8k:4,mbpp:8,tinygsm:0.5" \
        --device-batch-size=8 \
        --val-every=0

    python -m scripts.evaluate \
        --model sft:$SFT_TAG \
        --output "$OUT/${SFT_TAG}.json" \
        --save-outputs "$OUT/${SFT_TAG}_outputs.jsonl"

done
