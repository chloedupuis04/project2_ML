#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=05:00:00
#SBATCH --output=logs/d12regmix/d12-%j.log
# =============================================================================
# CS-433 compute-limited LLM project: d12 on a RegMix mixture (default: m16; MIX/TAG pick another one).
#
#   pretrain d12 on the mixture, by default 10% FineWeb / 80% FineMath / 10% CodeParrot (~1.0e18 FLOPs)
#   ->  SFT exactly as the baseline (GSM8K + MBPP + TinyGSM + a bit of SmolTalk)  ->  greedy decoding
#
# Same model, schedule and SFT as runs/baseline.sh; only the pretraining data changes. Total: ~35% of the 3e18 budget.
# Measured on 1xL40S: pretraining 154 min. (24.90 was with our earlier SFT: no SmolTalk, batch 256.)
#
# Needs the data built first (runs/data.sh, then configs/data/d12_m16.json for finemath16).
#
#   sbatch runs/d12regmix.sh                   # on Kuma (Slurm)
#   bash runs/d12regmix.sh                     # on a machine with a GPU, without Slurm
#   SKIP_PRETRAIN=1 SFT_TAG=d12_m16_bsft sbatch runs/d12regmix.sh   # reuse the base checkpoint, redo SFT + evaluation
#   TAG=d12_opt MIX="fineweb:0,finemath16:0.7,codeparrot:0.3" sbatch runs/d12regmix.sh   # the regression's optimum
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-d12_m16}"                  # tag of the base checkpoint
MIX="${MIX:-fineweb:0.1,finemath16:0.8,codeparrot:0.1}"   # pretraining mixture (token shares)
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG
OUT=results/d12_short
mkdir -p "$NANOCHAT_BASE_DIR" "$OUT"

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
# Up to 80% FineMath = 1.06B tokens, so finemath16 (16 shards) is used to avoid repeating documents.
# CodeParrot has ~0.42B usable tokens in all: above ~30% of 1.32B, code is repeated.
$LAUNCH scripts.base_train $SEP \
    --depth=12 --num-iterations=2520 \
    --mixture="$MIX" \
    --device-batch-size=8 \
    --model-tag=$TAG

fi

# -----------------------------------------------------------------------------
# SFT: exactly the baseline's (math, code, and a bit of general chat), so only the pretraining data differs
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + budget report; keep every answer for error analysis
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output $OUT/${SFT_TAG}.json --save-outputs $OUT/${SFT_TAG}_outputs.jsonl
