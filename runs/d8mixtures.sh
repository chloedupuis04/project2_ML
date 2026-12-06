#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=1-10
#SBATCH --output=logs/d8mixtures/mix-%A_%a.log
set -e
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
IFS=, read -r ID W M C <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" configs/mixtures/regmix.csv)"
mkdir -p results

python -m scripts.base_train --depth 8 --batch-size 256 --num-iterations 1908 --device-batch-size 8 \
    --mixture "fineweb:$W,finemath:$M,codeparrot:$C" --model-tag d8_$ID
python -m scripts.chat_sft --model-tag d8_$ID --mixture "gsm8k:4,mbpp:8,tinygsm:1" \
    --device-batch-size 8 --val-every -1
python -m scripts.evaluate --model sft:d8_$ID --output results/$ID.json --save-outputs results/${ID}_outputs.jsonl