#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:30:00
#SBATCH --array=1-28
#SBATCH --output=logs/d10mixtures/mix-%A_%a.log
# =============================================================================
# CS-433 compute-limited LLM project: RegMix rank-invariance check at d10.
#
#   the 28 mixtures of the d8 proxies (configs/mixtures/regmix.csv), one size up: d10 (70M scaling params),
#   12 tokens/param = 1605 steps x 512 x 1024 = 0.84B tokens (~4.2e17 FLOPs)  ->  baseline SFT  ->  greedy decoding
#
# Same recipe as the d8 _bsft runs, only the model size changes. Exploration only (not in B; ~1.2e19 FLOPs for all 28).
# Then: python -m scripts.regmix --suffix _d10   (and compare with --suffix _bsft, the d8 runs)
# FineMath comes from finemath16 (16 shards): 100% FineMath needs 0.84B tokens, more than the 8-shard source.
# Measured: ~25 min per d8 run on 1xL40S, so ~70 min here (F x tokens is 2.8x larger).
#
#   mkdir -p logs/d10mixtures && sbatch runs/d10mixtures.sh     # all 28 rows (at most 4 run at once: QOS limit)
#   sbatch --array=14,16 runs/d10mixtures.sh                    # some rows only
#   ROW=16 bash runs/d10mixtures.sh                             # one row, without Slurm
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"     # which mixture: row of regmix.csv (1 = m01)
IFS=, read -r ID W M C <<< "$(sed -n "$((ROW + 1))p" configs/mixtures/regmix.csv)"
[ -n "$C" ] || { echo "no row $ROW in configs/mixtures/regmix.csv"; exit 1; }
TAG=d10_$ID                            # tag of the base and SFT checkpoints
OUT=results/d10_proxies/sft_baseline
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "d10 on $ID: fineweb $W, finemath16 $M, codeparrot $C"

# -----------------------------------------------------------------------------
# Pretraining: d10, 12 tokens/param (the flags printed by: python -m scripts.plan_budget --depth 10)
$LAUNCH scripts.base_train $SEP \
    --depth=10 --num-iterations=1605 --batch-size=512 \
    --mixture="fineweb:$W,finemath16:$M,codeparrot:$C" \
    --device-batch-size=8 \
    --model-tag=$TAG

# -----------------------------------------------------------------------------
# SFT: exactly the baseline's, as for the d8 _bsft runs; only the final checkpoint is saved (disk space)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0

# -----------------------------------------------------------------------------
# Evaluate (official solver, greedy); <id>_d10.json is what scripts.regmix --suffix _d10 reads
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output $OUT/${ID}_d10.json --save-outputs $OUT/${ID}_d10_outputs.jsonl
