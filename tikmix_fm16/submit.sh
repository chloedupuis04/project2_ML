#!/usr/bin/env bash
# Run once from the repository root, after committing the campaign.
set -euo pipefail
export USER="${USER:-$(id -un)}"
[[ -f tikmix_fm16/run.sh && -d .venv ]] || { echo "Run from the repository root with the existing .venv"; exit 1; }
ROOT=results/tikmix/d14_fm16
mkdir -p "$ROOT/slurm"
export FM16_OLD_BASE="${FM16_OLD_BASE:-/scratch/$USER/nanochat_tikmix_final}"
export FM16_BASE="${FM16_BASE:-/scratch/$USER/nanochat_tikmix_fm16}"
PARTITION="${GPU_PARTITION:-l40s}"
PREP_PARTITION="${PREP_PARTITION:-$PARTITION}"
COMMON=(--account=cs-433 --qos=academic --cpus-per-task=8 --mem=32G --export=ALL --parsable
        --output="$ROOT/slurm/%x_%j.out" --error="$ROOT/slurm/%x_%j.err")
gpu=(--partition="$PARTITION" --gres=gpu:1)
# Kuma currently lists GPU partitions only. Try PREP_GRES=none if CPU-only jobs are permitted there.
prep_gpu=()
if [[ "${PREP_GRES:-gpu:1}" != none ]]; then prep_gpu=(--gres="${PREP_GRES:-gpu:1}"); fi
receipt="$ROOT/jobs_$(date +%Y%m%d_%H%M%S).tsv"
submit() {
    local label="$1"; shift
    local id
    id=$(sbatch "${COMMON[@]}" --job-name="fm16_$label" "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "Invalid job ID: $id" >&2; return 1; }
    printf '%s\t%s\n' "$label" "$id" >> "$receipt"
    echo "Submitted $label: $id" >&2
    printf '%s' "$id"
}
prep=$(submit prep --partition="$PREP_PARTITION" "${prep_gpu[@]}" --time="${PREP_TIME:-04:00:00}" tikmix_fm16/prepare.sh)
warm=$(submit warmup "${gpu[@]}" --dependency="afterok:$prep" --time=03:00:00 tikmix_fm16/run.sh warmup)
b=$(submit B "${gpu[@]}" --dependency="afterok:$prep" --time=14:00:00 tikmix_fm16/run.sh B)
a=$(submit A "${gpu[@]}" --dependency="afterok:$warm" --time=13:00:00 tikmix_fm16/run.sh A)
c=$(submit C "${gpu[@]}" --dependency="afterok:$warm" --time=13:00:00 tikmix_fm16/run.sh C)
static=$(submit static "${gpu[@]}" --dependency="afterok:$warm" --time=13:00:00 tikmix_fm16/run.sh static)
echo "Job IDs saved to $receipt"
squeue -j "$prep,$warm,$b,$a,$c,$static" || true
