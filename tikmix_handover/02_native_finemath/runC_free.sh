#!/bin/bash
# Run C: branch from seed42 at step 494; no reference penalty or artificial bounds.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
SEED=42
TAG="d14_tikmix_native_free_seed42"
OUT="$PWD/results/tikmix/d14_native_final/runC_free_seed42"
SOURCE_OUT="$PWD/results/tikmix/d14_native_final/seed42"
SOURCE_BASE="$NANOCHAT_BASE_DIR/base_checkpoints/d14_tikmix_native_final_seed42"
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"
RECIPE='gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0'
mkdir -p "$OUT"
# Never run two jobs against the same model directory.
exec 9>"$OUT/run.lock"
flock -n 9 || { echo 'Another native d14 job is using this directory'; exit 1; }
exec > >(tee -a "$OUT/run.log") 2>&1
source .venv/bin/activate
[[ "$NANOCHAT_BASE_DIR" = /scratch/"$USER"/* && -d "$NANOCHAT_BASE_DIR/data" && -s "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]] || { echo 'Missing prepared scratch data/tokenizer'; exit 1; }
COMMIT=$(git rev-parse HEAD)
[[ -s "$SOURCE_OUT/git_commit.txt" && "$(cat "$SOURCE_OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Run A commit differs or is missing; use the original code checkout'; exit 1; }
git diff --quiet HEAD -- tikmix_d14_native_final nanochat scripts || { echo 'Tracked training code differs from HEAD; inspect'; exit 1; }
if [[ -f "$OUT/git_commit.txt" ]]; then
    [[ "$(cat "$OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Git commit changed; use original commit for resume'; exit 1; }
else
    [[ ! -e "$BASE" && ! -e "$SFT" ]] || { echo 'Existing model directory without native run metadata; inspect'; exit 1; }
    printf '%s\n' "$COMMIT" > "$OUT/git_commit.txt"
fi
git status --short > "$OUT/git_status.txt"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
printf '%s\n' "$SEED" > "$OUT/seed.txt"
echo "Run C: seed $SEED; fixed analysis seed 1729; $TAG; delta=0, simplex only"
df -h "$NANOCHAT_BASE_DIR"
# This is shared free space only, not a personal quota guarantee.
[[ $(df -Pk "$NANOCHAT_BASE_DIR" | awk 'END{print $4}') -ge $((40*1024*1024)) ]] || { echo 'Less than 40 GiB free on scratch'; exit 1; }
python - <<'PY'
import torch,scipy
from nanochat.dataset import list_parquet_files
from tikmix_d14_native_final.influence import estimate
from nanochat.dataloader_tikmix import pure_loader
assert torch.cuda.is_available()
for n in ('finemath','codeparrot'):
    for s in ('train','val'):
        assert list_parquet_files(n,s), f'Missing {n}/{s}'
print('GPU:',torch.cuda.get_device_name(0))
PY
# Reuse the original planner validation, report checks and accounting.
# Override only the optimization objective and bounds, in this process only.
plan_c() {
python - "$@" <<'PYPLAN'
import json, sys, shutil, os
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from tikmix_d14_native_final import plan

def optimize_free(S, prior):
    S = np.asarray(S, dtype=float)
    if S.shape != (2, 2) or not np.isfinite(S).all():
        raise ValueError('Invalid influence matrix')
    A = S / np.maximum(np.max(np.abs(S), axis=1), 1e-8)[:, None]
    def objective(p):
        w = np.array([p, 1-p])
        q = A @ w
        entropy = -np.sum(w*np.log(np.maximum(w, 1e-15)))
        return float(np.std(q)-np.sum(q)-entropy)
    # Convex scalar objective on the probability simplex; entropy keeps
    # the solution interior for these bounded normalized influences.
    r = minimize_scalar(objective, bounds=(0., 1.), method='bounded',
                        options={'xatol': 1e-12, 'maxiter': 500})
    if not r.success or not 0 < r.x < 1:
        raise RuntimeError(f'Free optimization failed: {r.message}')
    p = float(r.x)
    w = np.array([p, 1-p])
    old, new = objective(prior[0]), objective(p)
    if new > old + 1e-8 or new > min(objective(0), objective(1))+1e-8:
        raise RuntimeError('Free optimization worsened objective')
    slopes = S[:,0]-S[:,1]
    lo = prior[0] if (slopes>0).any() else 0.
    hi = prior[0] if (slopes<0).any() else 1.
    return w, {'normalized_S': A.tolist(), 'previous_objective': old,
               'new_objective': new, 'objective_gain': old-new,
               'normalized_influence_change': (A@(w-prior)).tolist(),
               'strict_pareto_feasible_math_interval': [float(lo),float(hi)],
               'strict_pareto_satisfied': bool((S@(w-prior)>=-1e-10).all()),
               'total_variation': float(np.abs(w-prior).sum()/2),
               'alpha':1,'beta':1,'gamma':1,'delta':0,'math_bounds':[0.,1.]}

def branch(source_out, source_base, out, base, tag):
    source_out, source_base, out, base = map(Path, (source_out, source_base, out, base))
    ready = out/'branch_000494.done'
    step = 494
    names = ['model_000494.pt','optim_000494_rank0.pt','meta_000494.json']
    if ready.is_file():
        assert all((base/n).is_file() and (base/n).stat().st_size > 0 for n in names)
        assert (out/'schedule_000494.json').is_file()
        assert plan.read(out/'decision_000494.json')['delta']==0
        return
    assert not base.exists(), f'Unconfirmed branch directory {base}; inspect before retrying'
    assert (source_out/'stage_000494.done').is_file(), 'Run A warmup not confirmed'
    assert all((source_base/n).is_file() and (source_base/n).stat().st_size > 0 for n in names)
    cfg = plan.read(source_out/'schedule_000000.json')
    meta = plan.read(source_base/names[2])
    assert meta == plan.read(source_out/'meta_000494.json'), 'Source metadata mismatch'
    assert meta['user_config']['model_tag']=='d14_tikmix_native_final_seed42'
    plan.validate_meta(meta,cfg,step,42)
    reports = ['influence_000494_alignment.json','influence_000494_lambda10.json','influence_000494.json']
    alignment, old, report = [plan.read(source_out/n) for n in reports]
    # Validate original diagnostics and original decision BEFORE overriding optimize.
    plan.compare(alignment,old,report)
    _, guarded = plan.update(plan.read(source_out/'schedule_000000.json'),report,step)
    actual = plan.read(source_out/'decision_000494.json')
    assert np.allclose(plan.vec(guarded['selected']),plan.vec(actual['selected']),atol=1e-7,rtol=0)
    plan.optimize = optimize_free
    new_cfg, decision = plan.update(cfg,report,step)
    accounts = sorted((source_out/'attempts').glob('000494_*/report.json.account.json'))
    assert len(accounts)>=3, 'Missing first-checkpoint compute accounting'
    inherited = sum(plan.read(p)['gradient_flops_estimate']+plan.read(p)['curvature_flops_estimate_rough'] for p in accounts)
    assert np.isfinite(inherited) and inherited>0
    # New physical copies (not hardlinks), with an atomic directory publish.
    tmp = base.with_name(base.name+'.branch_tmp')
    tmp.mkdir(parents=False,exist_ok=False)
    for n in names[:2]: shutil.copyfile(source_base/n,tmp/n)
    shutil.copyfile(source_base/names[2],out/'source_meta_000494.json')
    meta['user_config']['model_tag']=tag
    plan.write(tmp/names[2],meta)
    plan.validate_meta(meta,plan.read(source_out/'schedule_000000.json'),step,42)
    for n in reports: shutil.copyfile(source_out/n,out/n)
    shutil.copyfile(source_out/'damping_comparison.json',out/'source_damping_comparison.json')
    for p in accounts:
        dst=out/'attempts'/p.parent.name/p.name
        dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,dst)
    shutil.copyfile(source_out/'schedule_000000.json',out/'schedule_000000.json')
    plan.write(out/'schedule_000494.json',new_cfg)
    plan.write(out/'decision_000494.json',decision)
    plan.write(out/'branch_provenance.json',{'source_model_tag':'d14_tikmix_native_final_seed42','source_step':step,
        'source_git_commit':(source_out/'git_commit.txt').read_text().strip(), 'new_model_tag':tag,
        'source_checkpoint':str(source_base), 'inherited_training_flops':meta['compute_ledger']['train_flops'],
        'inherited_analysis_flops_including_diagnostics':inherited,
        'metadata_change':'Only user_config.model_tag renamed; original metadata preserved separately',
        'note':'Inherited analysis costs are included in the per-lineage total; not newly executed by C. Shared warmup counts toward C training budget.'})
    tmp.rename(base)
    ready.touch()
    print('Branch ready; first free decision:',json.dumps(decision,indent=2))

if sys.argv[1]=='branch':
    branch(*sys.argv[2:])
else:
    plan.optimize = optimize_free
    plan.main()
PYPLAN
}
TRAIN=(python -m tikmix_d14_native_final.base_train_native)
plan_c branch "$SOURCE_OUT" "$SOURCE_BASE" "$OUT" "$BASE" "$TAG"
CFG="$OUT/schedule_000494.json"
# No --init-from in training. It is used ONLY by read-only influence analysis.
COMMON=(--device-type cuda --depth 14 --max-seq-len 1024 --window-pattern L --num-iterations 4936 --batch-size 512 --device-batch-size 16 --run dummy)
# Each attempt is stored separately, including partial compute accounting on failure.
analyze() {
    local method="$1" damping="$2" dest="$3" attempt
    [[ ! -s "$dest" ]] || return 0
    mkdir -p "$OUT/attempts"
    attempt=$(mktemp -d "$OUT/attempts/${STEP}_${method}_lambda${damping}.XXXXXX")
    printf '%s\n' "$(date -Is) $method lambda=$damping" > "$attempt/started.txt"
    if "${TRAIN[@]}" "${COMMON[@]}" --seed 1729 --data-seed 1729 \
        --mixture "$PRIOR" --init-from "$TAG:$END" \
        --influence-output "$attempt/report.json" --influence-method "$method" \
        --influence-targets finemath,codeparrot --influence-batch-size 1 \
        --influence-batches 512 --influence-curvature-batches 32 \
        --influence-damping "$damping" --influence-cg-steps 30 --influence-tol 0.05; then
        cp "$attempt/report.json" "$dest.tmp"; mv "$dest.tmp" "$dest"
        touch "$attempt/success.done"
    else
        touch "$attempt/failed.done"
        echo "Analysis failed at $END ($method, lambda=$damping). No silent fallback. Check $attempt and run.log."
        return 1
    fi
}
START=494
for END in 2471 3459 4936; do
    printf -v STEP '%06d' "$END"
    META="$BASE/meta_${STEP}.json"
    MODEL="$BASE/model_${STEP}.pt"
    OPTIM="$BASE/optim_${STEP}_rank0.pt"
    MARK="$OUT/stage_${STEP}.done"
    echo "=== Phase $START -> $END, config $CFG ==="
    if [[ ! -f "$MARK" ]]; then
        # A partial checkpoint must be inspected, not blindly overwritten.
        if [[ -e "$META" || -e "$MODEL" || -e "$OPTIM" ]]; then
            echo "Unconfirmed checkpoint at $END: inspect $BASE before restarting"; exit 1
        fi
        RESUME=()
        if (( START > 0 )); then RESUME=(--resume-from-step "$START"); fi
        "${TRAIN[@]}" "${COMMON[@]}" --mixture "$CFG" --model-tag "$TAG" \
            --seed "$SEED" --data-seed "$SEED" --stop-at-step "$END" --save-every -1 --eval-every 500 "${RESUME[@]}"
        for F in "$META" "$MODEL" "$OPTIM"; do [[ -s "$F" ]] || { echo "Missing $F"; exit 1; }; done
        plan_c validate "$META" "$CFG" "$END" "$SEED"
        cp "$META" "$OUT/meta_${STEP}.json"
        touch "$MARK"
    fi
    for F in "$META" "$MODEL" "$OPTIM"; do [[ -s "$F" ]] || { echo "Missing $F"; exit 1; }; done
    plan_c validate "$META" "$CFG" "$END" "$SEED"
    if (( END < 4936 )); then
        REPORT="$OUT/influence_${STEP}.json"
        NEXT="$OUT/schedule_${STEP}.json"
        DIAG="$OUT/decision_${STEP}.json"
        PRIOR=$(plan_c prior "$CFG" "$END")
        echo "=== Live d14 analysis at $END, prior $PRIOR ==="
        analyze hessian 5 "$REPORT"
        # Deterministic and atomic: safe to regenerate an untrained phase decision.
        plan_c update "$CFG" "$REPORT" "$END" "$NEXT" "$DIAG"
        CFG="$NEXT"
    fi
    START="$END"
done
cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
DATA_FLOPS=$(plan_c summary "$OUT" "$CFG")
echo "Estimated per-lineage C_data (including inherited first-checkpoint diagnostics and recorded failed attempts): $DATA_FLOPS"
if [[ ! -f "$OUT/sft.done" ]]; then
    [[ ! -e "$SFT" ]] || { echo "Existing unconfirmed SFT: $SFT; inspect before retrying"; exit 1; }
    python -m scripts.chat_sft --device-type cuda --model-tag "$TAG" --output-tag "$TAG" \
        --mixture "$RECIPE" --num-iterations 85 --batch-size 512 --device-batch-size 16 \
        --val-every 0 --save-every 85 --run dummy
    touch "$OUT/sft.done"
fi
python - "$SFT" "$OUT" "$RECIPE" <<'PY'
import sys,json,shutil
from pathlib import Path
sft,out=map(Path,sys.argv[1:3]); files=sorted(sft.glob('meta_*.json'))
assert files, 'Missing SFT metadata'
m=json.loads(files[-1].read_text()); assert m['user_config']['mixture']==sys.argv[3] and m['batch_size']==512
assert m['compute_ledger']['train_flops']<=3e18
assert (sft/f"model_{m['step']:06d}.pt").stat().st_size>0
shutil.copyfile(files[-1],out/'sft_meta.json')
print('Actual SFT steps:',m['step'])
PY
if [[ ! -s "$OUT/eval.json" ]]; then
    python -m scripts.evaluate --model "sft:$TAG" --data-flops "$DATA_FLOPS" \
        --output "$OUT/eval.json" --save-outputs "$OUT/eval_outputs.jsonl"
fi
python - "$OUT/eval.json" <<'PY'
import sys,json
m=json.load(open(sys.argv[1])); assert m['budget']['total_flops']<=3e18
print('Official final score:',m['summary']['final_score'])
PY
python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); s=json.loads((out/'summary.json').read_text()); p=json.loads((out/'branch_provenance.json').read_text())
s['inherited_data_flops_estimate']=p['inherited_analysis_flops_including_diagnostics']
s['additional_data_flops_estimate']=s['data_flops_estimate']-s['inherited_data_flops_estimate']
s['ablation']='delta=0; no artificial bounds; entropy retained; strict Pareto diagnostic only'
(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
PY
echo "Completed $TAG"
