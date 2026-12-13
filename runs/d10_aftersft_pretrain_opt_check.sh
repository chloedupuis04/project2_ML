#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --array=1-28
#SBATCH --output=logs/d10_aftersft_pretrain_opt_check/sft-%A_%a.log
# =============================================================================
# CS-433 compute-limited LLM project: does the pretraining optimum hold after the SFT optimisation?
#
#   the 28 d10 base checkpoints of runs/d10mixtures.sh (d10_m01 ... d10_m28, pretraining NOT redone)
#   ->  SFT with the best recipe of the SFT sweep (c04: gsm8k:8, mbpp:8, tinygsm100k:1)  ->  greedy decoding
#
# Then compare the two regressions over the same 28 base models:
#   python -m scripts.regmix --suffix _d10        # baseline SFT  (optimum 0/0.70/0.30 capped, 0/0.59/0.41 uncapped)
#   python -m scripts.regmix --suffix _d10_c04    # c04 SFT       (this script)
# Exploration only (not in B). ~8 min per row on 1xL40S (SFT ~140 steps + evaluation).
# Needs runs/d10mixtures.sh done (base checkpoints) and configs/data/sft_extra.json built (tinygsm100k).
#
#   mkdir -p logs/d10_aftersft_pretrain_opt_check && sbatch runs/d10_aftersft_pretrain_opt_check.sh
#   SFT_MIX="gsm8k:8,mbpp:8,tinygsm:2" SFT_SUFFIX=_c01 sbatch runs/d10_aftersft_pretrain_opt_check.sh   # another SFT recipe
#   ROW=16 bash runs/d10_aftersft_pretrain_opt_check.sh                                                 # one row, without Slurm
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"     # which mixture: row of regmix.csv (1 = m01)
IFS=, read -r ID W M C <<< "$(sed -n "$((ROW + 1))p" configs/mixtures/regmix.csv)"
[ -n "$C" ] || { echo "no row $ROW in configs/mixtures/regmix.csv"; exit 1; }
SFT_MIX="${SFT_MIX:-gsm8k:8,mbpp:8,tinygsm100k:1}"   # SFT recipe (default: c04, the best of the SFT sweep)
SFT_SUFFIX="${SFT_SUFFIX:-_c04}"                     # names the SFT checkpoint and the results
TAG=d10_$ID                            # base checkpoint, made by runs/d10mixtures.sh (only read here)
SFT_TAG=$TAG$SFT_SUFFIX                # SFT checkpoint
OUT=results/d10_proxies/sft$SFT_SUFFIX
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "SFT $SFT_MIX on $TAG (fineweb $W, finemath16 $M, codeparrot $C)"

# -----------------------------------------------------------------------------
# SFT on the existing d10 base checkpoint; only the final checkpoint is saved (disk space)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$SFT_MIX" \
    --device-batch-size=8 \
    --val-every=0

# -----------------------------------------------------------------------------
# Evaluate (official solver, greedy); <id>_d10_c04.json is what scripts.regmix --suffix _d10_c04 reads
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output $OUT/${ID}_d10${SFT_SUFFIX}.json --save-outputs $OUT/${ID}_d10${SFT_SUFFIX}_outputs.jsonl
