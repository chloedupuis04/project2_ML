#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --output=logs/d12regmix/d12-%j.log
# =============================================================================
# CS-433 compute-limited LLM project: d12 on the best RegMix mixture (m16).
#
#   pretrain d12 on 10% FineWeb / 80% FineMath / 10% CodeParrot (~1.0e18 FLOPs)
#   ->  SFT on GSM8K + MBPP + TinyGSM (no SmolTalk), batch 256  ->  greedy decoding
#
# Same model and schedule as runs/baseline.sh; only the data changes. Total: 34.4% of the 3e18 budget.
# Measured on 1xL40S: pretraining 154 min, SFT 1 min, evaluation 1 min. Validation score: 24.90.
#
# Needs the data built first (runs/data.sh, then configs/data/d12_m16.json for finemath16).
#
#   sbatch runs/d12regmix.sh                   # on Kuma (Slurm)
#   bash runs/d12regmix.sh                     # on a machine with a GPU, without Slurm
#   SKIP_PRETRAIN=1 sbatch runs/d12regmix.sh   # reuse the base checkpoint, redo SFT + evaluation
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-d12_m16}"                  # tag of the base and SFT checkpoints
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG
mkdir -p "$NANOCHAT_BASE_DIR" results

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Tokenizer: the fixed one, copied from the repository (runs/experiment.sh will run scripts.tok_train instead)
mkdir -p "$NANOCHAT_BASE_DIR/tokenizer"
cp tokenizer/* "$NANOCHAT_BASE_DIR/tokenizer/"

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, 12 tokens/param = 1.32B tokens, as the baseline.
# 80% FineMath = 1.06B tokens, so finemath16 (16 shards) is used to avoid repeating documents.
$LAUNCH scripts.base_train $SEP \
    --depth=12 --num-iterations=2520 \
    --mixture="fineweb:0.1,finemath16:0.8,codeparrot:0.1" \
    --device-batch-size=8 \
    --model-tag=$TAG

fi

# -----------------------------------------------------------------------------
# SFT: the recipe of the d8 mixture runs (no SmolTalk, batch 256: ~42 steps), so d8 and d12 compare directly
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1" \
    --batch-size=256 --device-batch-size=8 \
    --val-every=-1

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + budget report; keep every answer for error analysis
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output results/$TAG.json --save-outputs results/${TAG}_outputs.jsonl
