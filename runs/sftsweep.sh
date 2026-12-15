#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --array=1-11%4
#SBATCH --output=logs/sftsweep/sft-%A_%a.log
# =============================================================================
# CS-433 compute-limited LLM project: SFT sweep.
#
#   every SFT mixture of configs/sft/grid.txt on one fixed base checkpoint (default: d12_opt, pretrained on
#   0% FineWeb / 70% FineMath / 30% CodeParrot)  ->  greedy decoding
#
# Pretraining is not redone: only SFT + evaluation, ~1-5% of the 3e18 budget each (depends on the mixture size).
# Each row gets its own tag (<TAG>_<id>), so parallel tasks never share checkpoints or results.
#
#   mkdir -p logs/sftsweep && sbatch runs/sftsweep.sh           # rows 1-11 (phase A), 4 at a time
#   sbatch --array=12-15 runs/sftsweep.sh                       # phase B, after runs/data.sh built configs/data/sft_extra.json
#   TAG=d12_m16 sbatch --array=1,3,6 runs/sftsweep.sh           # interaction check: the same recipes on another base model
#   ROW=1 bash runs/sftsweep.sh                                 # one row, on a machine with a GPU, without Slurm
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
TAG="${TAG:-d12_opt}"                  # base checkpoint the SFT starts from
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"     # N-th non-comment line of the grid
read -r ID MIX <<< "$(grep -v '^#' configs/sft/grid.txt | sed -n "${ROW}p")"
[ -n "$MIX" ] || { echo "no row $ROW in configs/sft/grid.txt"; exit 1; }
SFT_TAG=${TAG}_$ID                     # tag of the SFT checkpoint and of the results
case "$TAG" in                          # results folder of the base checkpoint
    d12full*) OUT=results/d12_full_budget ;;
    d14full*) OUT=results/d14_full_budget ;;
    *)        OUT=results/d12_short_sft_sweep ;;
esac
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "SFT $ID on $TAG: $MIX"

# -----------------------------------------------------------------------------
# SFT: the baseline's settings, only the mixture changes; only the final checkpoint is saved (disk space)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="$MIX" \
    --device-batch-size=8 \
    --val-every=0

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + budget report; keep every answer for error analysis
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output $OUT/${SFT_TAG}.json --save-outputs $OUT/${SFT_TAG}_outputs.jsonl
