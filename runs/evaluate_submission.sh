#!/bin/bash
#SBATCH --job-name=eval_submission
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/reproduction/eval_submission-%j.log

set -e

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat

source .venv/bin/activate

python -m scripts.evaluate --submission submission/
