#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --array=10,14,16,8,20%3
#SBATCH --output=logs/coarse_grid/depth-%A_%a.log

set -e

export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

source .venv/bin/activate

DEPTH="${DEPTH:-$SLURM_ARRAY_TASK_ID}"

case "$DEPTH" in
    8)
        ITERATIONS=37757
        BATCH_SIZE=256
        DEVICE_BATCH_SIZE=8
        ;;
    10)
        ITERATIONS=11389
        BATCH_SIZE=512
        DEVICE_BATCH_SIZE=8
        ;;
    14)
        ITERATIONS=4952
        BATCH_SIZE=512
        DEVICE_BATCH_SIZE=8
        ;;
    16)
        ITERATIONS=3483
        BATCH_SIZE=512
        DEVICE_BATCH_SIZE=4
        ;;
    20)
        ITERATIONS=943
        BATCH_SIZE=1024
        DEVICE_BATCH_SIZE=4
        ;;
    *)
        echo "Invalid depth: $DEPTH"
        exit 1
        ;;
esac

TAG="d${DEPTH}_grid_full"
SFT_TAG="${TAG}_c04"

RESULTS_DIR=results/coarse_grid
mkdir -p "$RESULTS_DIR"

echo "Depth: $DEPTH"
echo "Pretraining iterations: $ITERATIONS"
echo "Pretraining batch size: $BATCH_SIZE"
echo "Device batch size: $DEVICE_BATCH_SIZE"

# Pretraining
python -m scripts.base_train \
    --depth="$DEPTH" \
    --num-iterations="$ITERATIONS" \
    --batch-size="$BATCH_SIZE" \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture="finemath16:0.7,codeparrot:0.3" \
    --model-tag="$TAG" \
    --run=dummy

# Optimized SFT
python -m scripts.chat_sft \
    --model-tag="$TAG" \
    --output-tag="$SFT_TAG" \
    --mixture="gsm8k:8,mbpp:8,tinygsm100k:1" \
    --batch-size=512 \
    --num-iterations=69 \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --val-every=0 \
    --save-every=0 \
    --run=dummy

# Evaluation
python -m scripts.evaluate \
    --model "sft:$SFT_TAG" \
    --output "$RESULTS_DIR/${SFT_TAG}.json" \
    --save-outputs "$RESULTS_DIR/${SFT_TAG}_outputs.jsonl"
