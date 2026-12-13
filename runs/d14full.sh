#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/d14full/d14full-%j.log
# =============================================================================
# CS-433 compute-limited LLM project: d14 on the whole budget, on the capped RegMix optimum.
#
#   pretrain d14 (164M scaling params) on 2.59B tokens (4936 steps x 512 x 1024 = 15.8 tokens/param, ~2.95e18 FLOPs)
#   on 0% FineWeb / 70% FineMath / 30% CodeParrot   (python -m scripts.plan_budget --depth 14 --fill)
#   ->  SFT twice from the same base checkpoint:
#         baseline SFT  -> results/d14_full_budget/d14full_opt.json      (compare with d12full_opt:     24.02)
#         c04 SFT       -> results/d14_full_budget/d14full_opt_c04.json  (compare with d12full_opt_c04: 25.56)
#
# Question: with B fixed, is a bigger model on fewer tokens better than d12 at 34.8 tokens/param?
# d14 sits in the compute-optimal range (12-20 tokens/param) and repeats the data less
# (CodeParrot ~1.85x, FineMath ~1.8x, vs ~2.7x at d12full).
# Each pipeline (pretraining + one SFT) is within B: baseline SFT 100.0%, c04 ~99.7%.
# Expected: ~5.3 s/step on 1xL40S (1.47x the d12 cost per step), so ~7.3 h of pretraining.
#
#   sbatch runs/d14full.sh
#   SKIP_PRETRAIN=1 sbatch --time=01:00:00 runs/d14full.sh    # redo the two SFTs only
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG=d14full_opt                        # tag of the base checkpoint
MIX="fineweb:0,finemath16:0.7,codeparrot:0.3"   # capped optimum (confirmed with c04: 0/0.73/0.27)
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the existing base checkpoint
OUT=results/d14_full_budget
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "d14 on the whole budget: $MIX"

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Pretraining: d14, all the budget left after the baseline SFT (python -m scripts.plan_budget --depth 14 --fill)
$LAUNCH scripts.base_train $SEP \
    --depth=14 --num-iterations=4936 --batch-size=512 \
    --mixture="$MIX" \
    --device-batch-size=8 \
    --model-tag=$TAG
fi

# -----------------------------------------------------------------------------
# SFT 1: exactly the baseline's, as for the d12full runs
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output $OUT/${TAG}.json --save-outputs $OUT/${TAG}_outputs.jsonl

# -----------------------------------------------------------------------------
# SFT 2: c04, the best recipe of the SFT sweep (row 19 of configs/sft/grid.txt), from the same base checkpoint
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=${TAG}_c04 \
    --mixture="gsm8k:8,mbpp:8,tinygsm100k:1" \
    --device-batch-size=8 \
    --val-every=0
$LAUNCH scripts.evaluate $SEP --model sft:${TAG}_c04 --output $OUT/${TAG}_c04.json --save-outputs $OUT/${TAG}_c04_outputs.jsonl
