#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/d8mixtures/data-%j.log
set -e
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
mkdir -p $NANOCHAT_BASE_DIR/tokenizer
cp tokenizer/* $NANOCHAT_BASE_DIR/tokenizer/
python -m scripts.prepare_data --config configs/data/regmix.json --num-workers 7