#!/bin/bash
# =============================================================================
# CS-433: TiKMiX-D-inspired offline curriculum experiment.
#   data/tokenizer (optional if already built) -> static proxy from scratch
#   -> group influence at checkpoints -> SLSQP + phase selection
#   -> optimized pretraining from scratch -> matched SFT + official evaluation
#   -> optional packaging of optimized model.
# Run from repository root on an allocated Kuma GPU (do not source):
#   bash runs/tikmix_full.sh
#   NPROC=4 bash runs/tikmix_full.sh             # training only; analysis is single GPU
#   DEPTH=12 STEPS=2520 BATCH_SIZE=512 SAVE_EVERY=210 TAG=d12_tikmix bash runs/tikmix_full.sh
#   PREPARE_DATA=1 DATA_CONFIG=configs/data/YOUR_CONFIG.json bash runs/tikmix_full.sh
# Default d6: 3000 steps x 256 x 1024 = 786,432,000 tokens per base model.
# No proxy weights are transferred to optimized training. Analysis costs are
# recorded separately, not silently declared exempt from the final budget.
# =============================================================================
set -euo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
DEPTH="${DEPTH:-6}"
STEPS="${STEPS:-3000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
DEVICE_BATCH="${DEVICE_BATCH:-32}"
SAVE_EVERY="${SAVE_EVERY:-250}"
TAG="${TAG:-d${DEPTH}_tikmix}"
PROXY_TAG="${PROXY_TAG:-${TAG}_static}"
OPT_TAG="${OPT_TAG:-${TAG}_optimized}"
OUT="${OUT:-results/tikmix/$TAG}"
STATIC_MIX="${STATIC_MIX:-configs/mixtures/tikmix_static.json}"
PREPARE_DATA="${PREPARE_DATA:-0}"
DATA_CONFIG="${DATA_CONFIG:-}"
SYNC_ENV="${SYNC_ENV:-1}"
# Set only to reuse a compatible proxy built by this script.
REUSE_PROXY="${REUSE_PROXY:-0}"
PACKED_MIXTURE="${PACKED_MIXTURE:-0}"
# Space-separated checkpoint steps. Default every second saved checkpoint,
# excluding the terminal checkpoint; include step 0 via ANALYZE_INITIAL=1.
CHECKPOINTS="${CHECKPOINTS:-}"
ANALYZE_INITIAL="${ANALYZE_INITIAL:-1}"
METHOD="${METHOD:-hessian}"
GRAD_BATCHES="${GRAD_BATCHES:-128}"
ANALYSIS_BATCH="${ANALYSIS_BATCH:-4}"
CURV_BATCHES="${CURV_BATCHES:-8}"
DAMPING="${DAMPING:-1.0}"
CG_STEPS="${CG_STEPS:-30}"
CG_TOL="${CG_TOL:-0.05}"
ALPHA="${ALPHA:-1}"
BETA="${BETA:-1}"
GAMMA="${GAMMA:-1}"
THRESHOLD="${THRESHOLD:-0.10}"
MIN_GAIN="${MIN_GAIN:-0.001}"
MIN_PHASE_STEPS="${MIN_PHASE_STEPS:-$SAVE_EVERY}"
PARETO="${PARETO:-1}"
SFT_MIX="${SFT_MIX:-gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0}"
SFT_STEPS="${SFT_STEPS:-85}"
PACKAGE="${PACKAGE:-0}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission_${OPT_TAG}}"
mkdir -p "$NANOCHAT_BASE_DIR" "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

# Python environment (as in baseline.sh).
command -v uv >/dev/null || { echo 'uv is required; install it before the GPU job.'; exit 1; }
if [ "$SYNC_ENV" = 1 ]; then
    [ -d .venv ] || uv venv
    uv sync --extra gpu
fi
source .venv/bin/activate
python -c 'import scipy' || uv pip install scipy
if [ "$NPROC" -gt 1 ]; then
    LAUNCH=(torchrun --standalone --nproc_per_node="$NPROC" -m)
    SEP=(--)
else
    LAUNCH=(python -m)
    SEP=()
fi
PACK=(); [ "$PACKED_MIXTURE" = 0 ] || PACK=(--packed-mixture)
PARETO_ARGS=(); [ "$PARETO" = 1 ] || PARETO_ARGS=(--no-pareto)
if [ "$PROXY_TAG" = "$OPT_TAG" ]; then echo 'Proxy and optimized tags must differ'; exit 1; fi
if [ "$STEPS" -le 0 ] || [ "$SAVE_EVERY" -le 0 ] || [ "$DEVICE_BATCH" -le 0 ] || [ "$NPROC" -le 0 ] || [ "$BATCH_SIZE" -le 0 ] || [ $((BATCH_SIZE % (DEVICE_BATCH*NPROC))) -ne 0 ]; then
    echo 'Invalid steps or batch size (global batch must be divisible by device batch x NPROC).'; exit 1
fi
if [ -z "$CHECKPOINTS" ]; then
    for ((s=SAVE_EVERY; s<STEPS; s+=2*SAVE_EVERY)); do CHECKPOINTS+=" $s"; done
fi
read -r -a POINTS <<< "$CHECKPOINTS"
if [ "${#POINTS[@]}" -eq 0 ]; then echo 'Choose at least one intermediate checkpoint'; exit 1; fi
for s in "${POINTS[@]}"; do
    if ! [[ "$s" =~ ^[1-9][0-9]*$ ]] || [ "$s" -ge "$STEPS" ] || [ $((s%SAVE_EVERY)) -ne 0 ]; then
        echo "Invalid analysis checkpoint $s (must be saved and before $STEPS)"; exit 1
    fi
done
if [ "$METHOD" != hessian ] && [ "$METHOD" != alignment ]; then echo 'Invalid METHOD'; exit 1; fi
[ ! -e "$NANOCHAT_BASE_DIR/base_checkpoints/$OPT_TAG" ] || { echo "Checkpoint tag already exists: $OPT_TAG. Choose a new TAG/OPT_TAG."; exit 1; }
for t in "$PROXY_TAG" "$OPT_TAG"; do
    [ ! -e "$NANOCHAT_BASE_DIR/chatsft_checkpoints/$t" ] || { echo "SFT checkpoint tag already exists: $t. Choose a new tag."; exit 1; }
done
if [ "$REUSE_PROXY" != 1 ] && [ -e "$NANOCHAT_BASE_DIR/base_checkpoints/$PROXY_TAG" ]; then
    echo 'Proxy tag already exists. Choose a new tag or use REUSE_PROXY=1 for a compatible proxy.'; exit 1
fi

# -----------------------------------------------------------------------------
# Step 1: standard pipeline and fixed tokenizer. Do not rebuild existing sources
# under an unrelated config: their fingerprints must match the training run.
if [ "$PREPARE_DATA" = 1 ]; then
    [ -n "$DATA_CONFIG" ] && [ -f "$DATA_CONFIG" ] || { echo 'Set DATA_CONFIG to your team data config'; exit 1; }
    [ "$REUSE_PROXY" != 1 ] || { echo 'Do not rebuild data while reusing proxy checkpoints'; exit 1; }
    python -m scripts.prepare_data --config "$DATA_CONFIG"
    python -m scripts.tok_train
fi
python - "$STATIC_MIX" "$NPROC" "$SFT_MIX" <<'PY'
import sys,json,torch,os
from pathlib import Path
from nanochat.dataset import load_mixture,list_parquet_files
assert torch.cuda.is_available() and torch.cuda.device_count()>=int(sys.argv[2]), 'Insufficient allocated GPUs'
root=Path(os.environ['NANOCHAT_BASE_DIR']); assert (root/'tokenizer/tokenizer.pkl').is_file(), 'Missing tokenizer; prepare data first'
cfg=json.load(open(sys.argv[1])); w=dict(load_mixture(sys.argv[1]))
assert set(w) in (
    {'finemath', 'codeparrot'},
    {'fineweb', 'finemath', 'codeparrot'}
), 'Expected two or three pretrain domains'
assert all(abs(float(cfg.get('validation_sources',w).get(n,0))-v)<1e-8 for n,v in w.items()), 'Use static mixture as fixed validation mixture'
for source in w:
    for split in ('train','val'):
        assert list_parquet_files(source,split), f'Missing {source}/{split}'
for entry in sys.argv[3].split(','):
    source=entry.split(':')[0]; assert (root/'data'/'sft'/source/'manifest.json').is_file() or (root/'data'/'sft'/source/'train.jsonl').is_file(), f'Check SFT source {source} in prepared data'
PY
# Reference planning report; uses the same requested tokens and SFT horizon.
python -m scripts.plan_budget --depth "$DEPTH" --max-seq-len 1024 \
    --pretrain-tokens "$((STEPS*BATCH_SIZE*1024))" --sft-steps "$SFT_STEPS" \
    --sft-batch-size "$BATCH_SIZE" | tee "$OUT/budget_plan.log"
# Conservative pretraining + SFT cap using the same model FLOP estimator.
# SFT is capped at SFT_STEPS and uses at most the pretraining context length.
python - "$DEPTH" "$STEPS" "$BATCH_SIZE" "$SFT_STEPS" <<'PYBUDGET'
import sys,torch
from nanochat.gpt import GPT,GPTConfig
from nanochat.compute import TOTAL_BUDGET_FLOPS
from nanochat.tokenizer import get_tokenizer
depth,steps,batch,sft_steps=map(int,sys.argv[1:]); assert sft_steps>0
width=((depth*64+127)//128)*128
with torch.device('meta'):
    model=GPT(GPTConfig(sequence_len=1024,vocab_size=get_tokenizer().get_vocab_size(),n_layer=depth,n_head=width//128,n_kv_head=width//128,n_embd=width,window_pattern='L'))
flops=model.estimate_flops()*batch*1024*(steps+sft_steps)
print(f'Conservative per-model pretraining + SFT estimate: {flops:.3e} FLOPs ({flops/TOTAL_BUDGET_FLOPS:.2%} of B)')
if flops>TOTAL_BUDGET_FLOPS: raise SystemExit('Planned model exceeds training budget; reduce STEPS or BATCH_SIZE.')
PYBUDGET

# -----------------------------------------------------------------------------
# Step 2: static proxy = matched static control (same packed loader as optimized).
# The proxy is independent of the optimized model's checkpoint lineage.
TRAIN_ARGS=(--depth "$DEPTH" --max-seq-len 1024 --window-pattern L --device-type cuda
    --num-iterations "$STEPS" --batch-size "$BATCH_SIZE" --device-batch-size "$DEVICE_BATCH"
    --save-every "$SAVE_EVERY" "${PACK[@]}")
if [ "$REUSE_PROXY" != 1 ]; then
    "${LAUNCH[@]}" scripts.base_train_tikmix "${SEP[@]}" "${TRAIN_ARGS[@]}" \
        --mixture "$STATIC_MIX" --model-tag "$PROXY_TAG" --run "$WANDB_RUN"
fi
# Confirm the proxy horizon, architecture and loader match the intended control.
python - "$NANOCHAT_BASE_DIR/base_checkpoints/$PROXY_TAG" "$DEPTH" "$STEPS" "$BATCH_SIZE" "$PACKED_MIXTURE" "$STATIC_MIX" "${POINTS[@]}" <<'PY'
import sys,json
from pathlib import Path
from nanochat.dataset import load_mixture
root=Path(sys.argv[1]); depth,steps,batch,packed=map(int,sys.argv[2:6]); weights=dict(load_mixture(sys.argv[6]))
for t in [*map(int,sys.argv[7:]),steps]:
    assert (root/f'model_{t:06d}.pt').is_file(), f'Missing model {t}'
    m=json.loads((root/f'meta_{t:06d}.json').read_text()); c=m['model_config']
    assert m['step']==t and c['n_layer']==depth and c['sequence_len']==1024 and c['window_pattern']=='L', 'Proxy architecture mismatch'
    assert m['batch_size']==batch and m['user_config']['num_iterations']==steps, 'Proxy horizon mismatch'
    assert bool(m.get('packed_mixture',False))==bool(packed), 'Proxy loader mismatch'
    assert all(set(m[k])==set(weights) and all(abs(m[k][n]-v)<1e-8 for n,v in weights.items()) for k in ('mixture','validation_mixture')), 'Proxy mixture mismatch'
    if 'mixture_schedule' in m:
        assert len(m['mixture_schedule']) == 1, 'Proxy must be static'
    elif 'curriculum' in m:
        assert len(m['curriculum']['phases']) == 1, 'Proxy must be static'
    else:
        raise AssertionError('Missing proxy schedule metadata')
PY

# -----------------------------------------------------------------------------
# Step 3: single-process influence analysis. Separate reports for each method.
# We never silently fall back to alignment if Hessian/CG fails.
REPORT_DIR="$OUT/influence_${METHOD}"
mkdir -p "$REPORT_DIR"
REPORTS=()
ANALYSIS_ARGS=(--num-iterations "$STEPS" --depth "$DEPTH" --max-seq-len 1024
    --window-pattern L --device-type cuda --mixture "$STATIC_MIX"
    --influence-method "$METHOD" --influence-targets finemath,codeparrot
    --influence-batches "$GRAD_BATCHES" --influence-batch-size "$ANALYSIS_BATCH"
    --influence-curvature-batches "$CURV_BATCHES" --influence-damping "$DAMPING"
    --influence-cg-steps "$CG_STEPS" --influence-tol "$CG_TOL")
if [ "$ANALYZE_INITIAL" = 1 ]; then
    REPORTS+=("$REPORT_DIR/S_0.json")
    python -m scripts.base_train_tikmix "${ANALYSIS_ARGS[@]}" --influence-output "${REPORTS[-1]}"
fi
for s in "${POINTS[@]}"; do
    REPORT="$REPORT_DIR/S_${s}.json"
    python -m scripts.base_train_tikmix "${ANALYSIS_ARGS[@]}" \
        --init-from "$PROXY_TAG:$s" --influence-output "$REPORT"
    REPORTS+=("$REPORT")
done

# -----------------------------------------------------------------------------
# Step 4: optimize proportions and phase boundaries on CPU.
OPT_MIX="$OUT/tikmix_optimized.json"
python -m scripts.optimize_tikmix "${REPORTS[@]}" --steps "$STEPS" \
    --alpha "$ALPHA" --beta "$BETA" --gamma "$GAMMA" --threshold "$THRESHOLD" \
    --min-gain "$MIN_GAIN" --min-phase-steps "$MIN_PHASE_STEPS" \
    "${PARETO_ARGS[@]}" --output "$OPT_MIX"
# Record analysis FLOP estimates and proxy training compute separately for reporting.
python - "$OUT/analysis_compute.json" "$NANOCHAT_BASE_DIR/base_checkpoints/$PROXY_TAG/meta_$(printf '%06d' "$STEPS").json" "${REPORTS[@]}" <<'PY'
import json,sys
from pathlib import Path
m=json.loads(Path(sys.argv[2]).read_text()); rs=[json.loads(Path(p).read_text()) for p in sys.argv[3:]]
g=sum(r['gradient_flops_estimate'] for r in rs); h=sum(r['curvature_flops_estimate_rough'] for r in rs)
out={'gradient_flops_estimate':g,'hvp_flops_estimate_rough':h,'analysis_flops_estimate_rough':g+h,'proxy_compute_ledger':m['compute_ledger'],'reports':sys.argv[3:],'notes':'Estimates exclude solver vector operations, CPU optimization and failed/repeated analyses. Declare separately with confirmed course classification; no proxy weights transferred.'}
Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
PY

# -----------------------------------------------------------------------------
# Step 5: optimized pretraining FROM SCRATCH. No --init-from / --resume-from-step.
"${LAUNCH[@]}" scripts.base_train_tikmix "${SEP[@]}" "${TRAIN_ARGS[@]}" \
    --mixture "$OPT_MIX" --model-tag "$OPT_TAG" --run "$WANDB_RUN"

# -----------------------------------------------------------------------------
# Step 6: identical SFT and official validation on both models, no RL.
for MODEL_TAG in "$PROXY_TAG" "$OPT_TAG"; do
    "${LAUNCH[@]}" scripts.chat_sft "${SEP[@]}" \
        --model-tag "$MODEL_TAG" --output-tag "$MODEL_TAG" \
        --mixture "$SFT_MIX" --batch-size "$BATCH_SIZE" --num-iterations "$SFT_STEPS" \
        --device-batch-size "$DEVICE_BATCH" --val-every 0 --save-every 25 \
        --run "$WANDB_RUN"
    "${LAUNCH[@]}" scripts.evaluate "${SEP[@]}" --model "sft:$MODEL_TAG" \
        --output "$OUT/${MODEL_TAG}_eval.json"
done

# Step 7: optional packaging (choose winner and confirm accounting before submitting).
if [ "$PACKAGE" = 1 ]; then
    python -m scripts.make_submission --model "sft:$OPT_TAG" \
        --runner runs/tikmix_full.sh --out "$SUBMISSION_DIR"
    python -m scripts.evaluate --submission "$SUBMISSION_DIR"
fi

echo "Completed: $OUT"
echo 'Compare the two evaluation JSONs; inspect optimized schedule and diagnostics.'
echo 'Fill in the data card and record exact configuration and all data-optimization costs before submission.'
