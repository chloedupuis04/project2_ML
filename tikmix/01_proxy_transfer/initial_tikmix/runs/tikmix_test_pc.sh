#!/bin/bash
# =============================================================================
# CS-433: TiKMiX smoke test on one allocated Kuma GPU.
#   existing checkpoint -> alignment -> damped Hessian influence -> SLSQP
#   -> optional 20-step pretraining smoke test (no SFT, no submission).
# Run from repository root (do not source this script):
#   bash runs/tikmix_test.sh
#   PROXY_TAG=d6_A_static CHECKPOINT=500 bash runs/tikmix_test.sh
#   DAMPING=10 CG_STEPS=60 bash runs/tikmix_test.sh
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
PROXY_TAG="${PROXY_TAG:-d6_A_static}"
CHECKPOINT="${CHECKPOINT:-500}"
STEPS="${STEPS:-3000}"
DAMPING="${DAMPING:-1.0}"
CG_STEPS="${CG_STEPS:-30}"
CG_TOL="${CG_TOL:-0.05}"
GRAD_BATCHES="${GRAD_BATCHES:-4}"
CURV_BATCHES="${CURV_BATCHES:-2}"
ANALYSIS_BATCH="${ANALYSIS_BATCH:-1}"
SMOKE_TRAIN="${SMOKE_TRAIN:-1}"
SYNC_ENV="${SYNC_ENV:-1}"
STATIC_MIX="${STATIC_MIX:-configs/mixtures/tikmix_static.json}"
OUT="${OUT:-results/tikmix/test_$(date +%Y%m%d_%H%M%S)_$$}"
mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1

# Python environment (same setup as baseline.sh).
command -v uv >/dev/null || { echo 'uv is required; install it before the GPU job.'; exit 1; }
if [ "$SYNC_ENV" = 1 ]; then
    [ -d .venv ] || uv venv
    uv sync --extra gpu
fi
source .venv/bin/activate
python -c 'import scipy' || uv pip install scipy

# -----------------------------------------------------------------------------
# Reuse the existing tokenizer and pretraining data. Check the exact checkpoint.
META=$(printf '%s/base_checkpoints/%s/meta_%06d.json' "$NANOCHAT_BASE_DIR" "$PROXY_TAG" "$CHECKPOINT")
MODEL=$(printf '%s/base_checkpoints/%s/model_%06d.pt' "$NANOCHAT_BASE_DIR" "$PROXY_TAG" "$CHECKPOINT")
for FILE in "$META" "$MODEL" "$STATIC_MIX" "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl"; do
    [ -f "$FILE" ] || { echo "Missing $FILE"; exit 1; }
done
python - "$META" "$CHECKPOINT" "$STEPS" <<'PY'
import json,sys,torch
from nanochat.dataset import list_parquet_files
m=json.load(open(sys.argv[1])); t=int(sys.argv[2]); total=int(sys.argv[3])
assert torch.cuda.is_available(), 'Run inside a GPU allocation'
assert 0<t<total and m['step']==t, 'Checkpoint must be within the proxy horizon'
assert m['model_config']['n_layer']==6 and m['model_config']['sequence_len']==1024, 'Smoke training is configured for d6 / 1024'
for source in ('fineweb','finemath','codeparrot'):
    for split in ('train','val'):
        assert list_parquet_files(source,split), f'Missing {source}/{split}'
PY

# -----------------------------------------------------------------------------
# Step 1: check gradient alignment and then the Hessian solver independently.
for METHOD in alignment hessian; do
    python -m scripts.base_train_tikmix \
        --device-type cuda --num-iterations "$STEPS" \
        --init-from "$PROXY_TAG:$CHECKPOINT" --mixture "$STATIC_MIX" \
        --influence-method "$METHOD" --influence-targets finemath,codeparrot \
        --influence-batches "$GRAD_BATCHES" --influence-batch-size "$ANALYSIS_BATCH" \
        --influence-curvature-batches "$CURV_BATCHES" \
        --influence-damping "$DAMPING" --influence-cg-steps "$CG_STEPS" \
        --influence-tol "$CG_TOL" --influence-output "$OUT/S_${METHOD}.json"
    python -m scripts.optimize_tikmix "$OUT/S_${METHOD}.json" \
        --steps "$STEPS" --min-phase-steps 250 --threshold 0.10 \
        --output "$OUT/mixture_${METHOD}.json"
done

# -----------------------------------------------------------------------------
# Step 2: optional tiny training from scratch using the Hessian-derived schedule.
# Its fractions are rescaled to 20 steps; this checks plumbing, not accuracy.
if [ "$SMOKE_TRAIN" = 1 ]; then
    TAG="d6_tikmix_smoke_$(date +%Y%m%d_%H%M%S)_$$"
    python -m scripts.base_train_tikmix \
        --depth 6 --max-seq-len 1024 --window-pattern L --device-type cuda \
        --num-iterations 20 --batch-size 32 --device-batch-size 8 \
        --mixture "$OUT/mixture_hessian.json" --packed-mixture \
        --model-tag "$TAG" --save-every 10 --eval-every 10 \
        --eval-tokens 32768 --sample-every -1
fi

echo "TiKMiX smoke test completed: $OUT"
echo 'Inspect the influence matrices, CG residuals and mixture diagnostics before the full run.'
