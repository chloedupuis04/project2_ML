#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=1-17
#SBATCH --output=logs/d8mixtures/mix-%A_%a.log
# =============================================================================
# CS-433 compute-limited LLM project: RegMix proxy runs, one d8 per pretraining mixture.
#
#   mixture N = row N of configs/mixtures/regmix.csv (fineweb, finemath, codeparrot shares)
#   ->  pretrain d8 on it (0.5B tokens)  ->  SFT as the baseline  ->  greedy decoding
#
# Each run: 5.1% of the 3e18 budget (exploration: not counted in B).
# Measured on 1xL40S: pretraining ~25 min, SFT and evaluation a few min. Up to 4 run at once on Kuma.
#
# Needs the data built first (runs/data.sh).
#
#   sbatch --array=7 runs/d8mixtures.sh          # one mixture (m07)
#   sbatch --array=11-17 runs/d8mixtures.sh      # several; always give --array, the default runs all 17
#   ROW=7 bash runs/d8mixtures.sh                # without Slurm
#   SKIP_PRETRAIN=1 SFT_SUFFIX=_bsft sbatch --array=1-17 runs/d8mixtures.sh   # redo SFT + evaluation only
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"     # which mixture: row of regmix.csv (1 = m01)
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse the existing base checkpoint d8_<id>
SFT_SUFFIX="${SFT_SUFFIX:-}"           # added to the SFT checkpoint and results names, e.g. _bsft
case "$SFT_SUFFIX" in                     # one results folder per SFT
    ""|_bsft) OUT=results/d8_proxies/sft_baseline; SFT_SUFFIX=_bsft ;;
    *)        OUT=results/d8_proxies/sft$SFT_SUFFIX ;;
esac
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# The mixture: line ROW+1 of the csv (line 1 is the header)
IFS=, read -r ID W M C <<< "$(sed -n "$((ROW + 1))p" configs/mixtures/regmix.csv)"
TAG=d8_$ID
SFT_TAG=$TAG$SFT_SUFFIX

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Pretraining: d8 (42M scaling params), context 1024, 12 tokens/param = 0.5B tokens.
# Batch 256 is the size base_train would pick automatically for this many tokens.
$LAUNCH scripts.base_train $SEP \
    --depth=8 --num-iterations=1908 --batch-size=256 \
    --mixture="fineweb:$W,finemath:$M,codeparrot:$C" \
    --device-batch-size=8 \
    --model-tag=$TAG

fi

# -----------------------------------------------------------------------------
# SFT: exactly the baseline's, the same for every mixture (batch inherited from pretraining: 256)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + budget report; keep every answer for error analysis
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output $OUT/$ID$SFT_SUFFIX.json --save-outputs $OUT/$ID${SFT_SUFFIX}_outputs.jsonl
