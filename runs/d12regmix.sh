#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --output=logs/d12regmix/d12-%j.log
set -e
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
TAG=d12_m16
mkdir -p results

python -m scripts.base_train --depth 12 --num-iterations 2520 --device-batch-size 8 \
    --mixture "fineweb:0.1,finemath16:0.8,codeparrot:0.1" --model-tag $TAG
python -m scripts.chat_sft --model-tag $TAG --mixture "gsm8k:4,mbpp:8,tinygsm:1" \
    --batch-size 256 --device-batch-size 8 --val-every -1
python -m scripts.evaluate --model sft:$TAG --output results/$TAG.json --save-outputs results/${TAG}_outputs.jsonl