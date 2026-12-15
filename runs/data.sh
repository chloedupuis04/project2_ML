#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/d8mixtures/data-%j.log
# =============================================================================
# CS-433 compute-limited LLM project: build the data of our experiments (CPU work, no budget).
#
#   configs/data/regmix.json: FineWeb (4 shards), FineMath (8), CodeParrot (10, all) + GSM8K, MBPP, TinyGSM, SmolTalk
#   configs/data/d12_m16.json: finemath16 (16 shards of FineMath) for the d12 run
#   configs/data/sft_extra.json: TinyGSM (100K), MetaMathQA (50K), Magicoder (50K) for the SFT sweep (phase B)
#
# Every source goes through the standard pipeline (dedup + decontamination + manifests). Sources already
# built are skipped, and files already downloaded are not fetched again.
# The GPU is not used, but the academic QOS requires one per job.
#
#   sbatch runs/data.sh
#   bash runs/data.sh        # without Slurm
# =============================================================================
set -e
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline, 7 workers (8 CPUs per GPU on Kuma's L40S)
python -m scripts.prepare_data --config configs/data/regmix.json --num-workers 7
python -m scripts.prepare_data --config configs/data/d12_m16.json --num-workers 7
python -m scripts.prepare_data --config configs/data/sft_extra.json --num-workers 7

# -----------------------------------------------------------------------------
# Tokenizer: the fixed one, copied from the repository (runs/experiment.sh will run scripts.tok_train instead)
mkdir -p "$NANOCHAT_BASE_DIR/tokenizer"
cp tokenizer/* "$NANOCHAT_BASE_DIR/tokenizer/"
