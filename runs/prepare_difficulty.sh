#!/bin/bash
#SBATCH --job-name=prep_difficulty
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/difficulty/prep-%j.log

set -e

source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export PYTHONUNBUFFERED=1

python -m scripts.prepare_data \
    --config configs/data/difficulty_selection.json \
    --num-workers 4
