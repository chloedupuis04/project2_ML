#!/bin/bash
#SBATCH --job-name=difficulty_sft
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/difficulty/sft-%j.log

set -e

source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1

: "${VARIANT:?Specify VARIANT}"
: "${MIXTURE:?Specify MIXTURE}"

TAG="d12_difficulty_${VARIANT}"

echo "Experiment: $VARIANT"
echo "Mixture: $MIXTURE"

# Supervised fine-tuning
python -m scripts.chat_sft \
    --source=base \
    --model-tag=d12_rl_short \
    --model-step=2520 \
    --output-tag="$TAG" \
    --mixture="$MIXTURE" \
    --batch-size=512 \
    --max-seq-len=1024 \
    --device-batch-size=8 \
    --num-iterations=69 \
    --val-every=0

# Evaluation
python -m scripts.evaluate \
    --model "sft:$TAG" \
    --output "results/difficulty/${TAG}.json" \
    --save-outputs "results/difficulty/${TAG}_outputs.jsonl"
