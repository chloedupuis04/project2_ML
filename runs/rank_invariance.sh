#!/bin/bash

#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --array=1,3,7,14,16,23%4
#SBATCH --output=logs/rank_invariance/mix-%A_%a.log

# Rank invariance experiment:
# Compare d8 and d12 at fixed pretraining tokens (500M).

set -e

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"

NPROC="${NPROC:-1}"
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"

DEPTH="${DEPTH:-12}"
ITERATIONS="${ITERATIONS:-1908}"
BATCH_SIZE="${BATCH_SIZE:-256}"

RESULTS_DIR=results/rank_invariance

mkdir -p "$RESULTS_DIR"

source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -m"
    SEP=""
fi

# Read the mixture from Adrien's CSV
IFS=, read -r ID W M C <<< "$(sed -n "$((ROW + 1))p" configs/mixtures/regmix.csv)"

TAG=d${DEPTH}_${ITERATIONS}steps_$ID
SFT_TAG=${TAG}_bsft

# 1. Pretraining
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH \
    --num-iterations=$ITERATIONS \
    --batch-size=$BATCH_SIZE \
    --mixture="fineweb:$W,finemath:$M,codeparrot:$C" \
    --device-batch-size=8 \
    --model-tag=$TAG

# 2. Supervised fine-tuning
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 \
    --save-every=0

# 3. Evaluation
$LAUNCH scripts.evaluate $SEP \
    --model sft:$SFT_TAG \
    --output "$RESULTS_DIR/${SFT_TAG}.json" \
    --save-outputs "$RESULTS_DIR/${SFT_TAG}_outputs.jsonl"
