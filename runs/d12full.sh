#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=10:00:00
#SBATCH --array=1-3
#SBATCH --output=logs/d12full/d12full-%A_%a.log
# =============================================================================
# CS-433 compute-limited LLM project: d12 on the whole budget, for 3 mixtures.
#
#   pretrain d12 on 3.83B tokens (7309 steps x 512 x 1024 = 34.8 tokens/param, ~2.97e18 FLOPs)
#   ->  SFT exactly as the baseline  ->  greedy decoding.  Total: ~100% of the 3e18 budget.
#
# Question: does the best code share change when the model trains ~3x longer? CodeParrot has ~0.42B usable
# tokens, so here 30% code repeats it ~2.7x, 20% ~1.8x, 10% ~0.9x (no repetition); FineMath (finemath16) also
# repeats a bit at 70-80%. The epoch counters in the log show the exact repetition of each source.
# Rows 1 and 3 are the mixtures of d12_opt (15.47) and d12_m16_bsft (12.35) at 1.32B tokens: short vs long.
# Measured: ~3.6 s/step on 1xL40S, so ~7.5 h of pretraining.
#
#   mkdir -p logs/d12full && sbatch runs/d12full.sh       # the 3 rows
#   ROW=2 bash runs/d12full.sh                            # one row, without Slurm
# =============================================================================
set -e
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat}"
NPROC="${NPROC:-1}"
ROW="${ROW:-$SLURM_ARRAY_TASK_ID}"
case "$ROW" in
    1) ID=opt; MIX="fineweb:0,finemath16:0.7,codeparrot:0.3" ;;    # the regression's optimum
    2) ID=c20; MIX="fineweb:0,finemath16:0.8,codeparrot:0.2" ;;    # less code, less repetition
    3) ID=m16; MIX="fineweb:0.1,finemath16:0.8,codeparrot:0.1" ;;  # m16: no code repetition
    *) echo "no row $ROW"; exit 1 ;;
esac
TAG=d12full_$ID                        # tag of the base and SFT checkpoints, and of the results
OUT=results/d12_full_budget
mkdir -p "$OUT"

# Python environment: installed once on the login node (uv sync --frozen --extra gpu)
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "d12 on the whole budget, $ID: $MIX"

# -----------------------------------------------------------------------------
# Pretraining: d12, all the budget left after the baseline SFT (python -m scripts.plan_budget --depth 12 --fill)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --num-iterations=7309 --batch-size=512 \
    --mixture="$MIX" \
    --device-batch-size=8 \
    --model-tag=$TAG

# -----------------------------------------------------------------------------
# SFT: exactly the baseline's, so only the pretraining length and mixture differ from the d12 runs
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25

# -----------------------------------------------------------------------------
# Evaluate (official solver, greedy) + budget report: C_total must stay within B
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output $OUT/${TAG}.json --save-outputs $OUT/${TAG}_outputs.jsonl
