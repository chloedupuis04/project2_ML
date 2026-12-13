#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --output=logs/d12full_uncapped_opt/d12full_unc-%j.log
# =============================================================================
# CS-433 compute-limited LLM project: d12 on the whole budget, on the UNCAPPED RegMix optimum.
#
#   pretrain d12 on 3.83B tokens (7309 steps x 512 x 1024, ~2.97e18 FLOPs) on the optimum of the d10 regression
#   without the 30% code cap: 0% FineWeb / 59.4% FineMath / 40.6% CodeParrot
#   ->  SFT twice from the same base checkpoint:
#         baseline SFT  -> results/d12_full_budget/d12full_unc.json      (compare with d12full_opt: 24.02, 0/0.70/0.30)
#         c04 SFT       -> results/d12_full_budget/d12full_unc_c04.json  (compare with d12full_opt_c04)
#
# Question: is the capped optimum (30% code) leaving anything on the table? The regression predicts ~+0.1 points,
# far below the ~4-point run-to-run noise. CodeParrot (~0.42B usable tokens) is repeated ~3.7x here (2.7x at 30%).
# Each pipeline (pretraining + one SFT) is ~100% of B: the baseline SFT fits exactly, c04 is ~100.7% (5% tolerance).
# Measured: ~3.6 s/step on 1xL40S, so ~7.3 h of pretraining + 2 x ~10 min of SFT and evaluation.
#
#   sbatch runs/d12full_uncapped_opt.sh
#   SKIP_PRETRAIN=1 sbatch --time=01:00:00 runs/d12full_uncapped_opt.sh    # redo the two SFTs only
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG=d12full_unc                        # tag of the base checkpoint
MIX="fineweb:0,finemath16:0.594,codeparrot:0.406"   # uncapped optimum of: python -m scripts.regmix --suffix _d10
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the existing base checkpoint
OUT=results/d12_full_budget
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "d12 on the whole budget, uncapped optimum: $MIX"

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Pretraining: d12, all the budget left after the baseline SFT (python -m scripts.plan_budget --depth 12 --fill)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --num-iterations=7309 --batch-size=512 \
    --mixture="$MIX" \
    --device-batch-size=8 \
    --model-tag=$TAG
fi

# -----------------------------------------------------------------------------
# SFT 1: exactly the baseline's, as for the other d12full runs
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
