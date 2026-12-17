#!/bin/bash
# Submit from repository root; one GPU, one native d14 training lineage.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-/scratch/$USER/nanochat_tikmix_final}"
# Late adaptation ablation: branch the seed-42 static control at step 2471.
SEED=42
TAG="d14_tikmix_native_late_seed42"
OUT="$PWD/results/tikmix/d14_native_final/runD_late_seed42"
SOURCE_OUT="$PWD/results/tikmix/d14_native_final/static70_seed42"
SOURCE_BASE="$NANOCHAT_BASE_DIR/base_checkpoints/d14_tikmix_static_control_seed42"
# Require a published checkpoint, not a still-running save.
[[ -f "$OUT/branch_002471.done" || -f "$SOURCE_OUT/stage_002471.done" ]] || { echo 'Static control has not confirmed step 2471. Submit after its checkpoint is ready.'; exit 1; }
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
[[ -s "$SOURCE_OUT/git_commit.txt" && "$(cat "$SOURCE_OUT/git_commit.txt")" = "$COMMIT" ]] || { echo 'Static control commit differs or is missing; use original checkout'; exit 1; }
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
echo "Training seed $SEED; fixed analysis seed 1729; $TAG"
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
PLAN=(python -m tikmix_d14_native_final.plan)
TRAIN=(python -m tikmix_d14_native_final.base_train_native)
CFG="$OUT/schedule_000000.json"
# Copy only the branch checkpoint; never mutate static control or A/B/C.
python - "$SOURCE_OUT" "$SOURCE_BASE" "$OUT" "$BASE" "$TAG" <<'PYBRANCH'
import sys, shutil
from pathlib import Path
from tikmix_d14_native_final import plan
source_out, source_base, out, base = map(Path,sys.argv[1:5])
tag=sys.argv[5]
step=2471
names=['model_002471.pt','optim_002471_rank0.pt','meta_002471.json']
ready=out/'branch_002471.done'
cfg=plan.init()
if ready.is_file():
    assert all((base/n).is_file() and (base/n).stat().st_size>0 for n in names)
    assert plan.read(out/'schedule_000000.json') == cfg
    plan.validate_meta(plan.read(base/names[2]),cfg,step,42)
else:
    assert not base.exists(), f'Unconfirmed branch directory {base}; inspect before retrying'
    assert (source_out/'stage_002471.done').is_file(), 'Static checkpoint not confirmed'
    assert all((source_base/n).is_file() and (source_base/n).stat().st_size>0 for n in names), 'Source checkpoint missing'
    assert plan.read(source_out/'schedule_000000.json') == cfg, 'Source schedule is not the expected constant 70/30'
    meta=plan.read(source_base/names[2])
    assert meta==plan.read(source_out/names[2]), 'Source metadata mismatch'
    assert meta['user_config']['model_tag']=='d14_tikmix_static_control_seed42'
    plan.validate_meta(meta,cfg,step,42)
    warm=plan.read(source_out/'meta_000494.json')
    plan.validate_meta(warm,cfg,494,42)
    tmp=base.with_name(base.name+'.branch_tmp')
    tmp.mkdir(parents=False,exist_ok=False)
    for n in names[:2]: shutil.copyfile(source_base/n,tmp/n)
    shutil.copyfile(source_base/names[2],out/'source_meta_002471.json')
    shutil.copyfile(source_out/'meta_000494.json',out/'meta_000494.json')
    meta['user_config']['model_tag']=tag
    plan.write(tmp/names[2],meta)
    plan.validate_meta(meta,cfg,step,42)
    plan.write(out/'schedule_000000.json',cfg)
    plan.write(out/'meta_002471.json',meta)
    plan.write(out/'branch_provenance.json',{'source_model_tag':'d14_tikmix_static_control_seed42','source_step':step,'new_model_tag':tag,'source_git_commit':(source_out/'git_commit.txt').read_text().strip(),'inherited_training_flops':meta['compute_ledger']['train_flops'],'inherited_data_flops_estimate':0,'metadata_change':'Only user_config.model_tag renamed; original metadata preserved','note':'Fixed 70/30 before step 2471; inherited pretraining fully counted. Step 494 metadata is inherited, not a local model checkpoint.'})
    tmp.rename(base)
    ready.touch()
print('Shared static checkpoint verified; late adaptation starts at step 2471')
PYBRANCH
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
# First analysis uses the inherited static checkpoint, with the original guarded objective.
STEP=002471
END=2471
PRIOR=$("${PLAN[@]}" prior "$CFG" "$END")
analyze hessian 5 "$OUT/influence_${STEP}.json"
"${PLAN[@]}" update "$CFG" "$OUT/influence_${STEP}.json" "$END" "$OUT/schedule_${STEP}.json" "$OUT/decision_${STEP}.json"
CFG="$OUT/schedule_${STEP}.json"
START=2471
for END in 3459 4936; do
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
        "${PLAN[@]}" validate "$META" "$CFG" "$END" "$SEED"
        cp "$META" "$OUT/meta_${STEP}.json"
        touch "$MARK"
    fi
    for F in "$META" "$MODEL" "$OPTIM"; do [[ -s "$F" ]] || { echo "Missing $F"; exit 1; }; done
    "${PLAN[@]}" validate "$META" "$CFG" "$END" "$SEED"
    if (( END < 4936 )); then
        REPORT="$OUT/influence_${STEP}.json"
        NEXT="$OUT/schedule_${STEP}.json"
        DIAG="$OUT/decision_${STEP}.json"
        PRIOR=$("${PLAN[@]}" prior "$CFG" "$END")
        echo "=== Live d14 analysis at $END, prior $PRIOR ==="
        analyze hessian 5 "$REPORT"
        # Deterministic and atomic: safe to regenerate an untrained phase decision.
        "${PLAN[@]}" update "$CFG" "$REPORT" "$END" "$NEXT" "$DIAG"
        CFG="$NEXT"
    fi
    START="$END"
done
cp "$BASE/meta_004936.json" "$OUT/base_meta.json"
# plan.summary assumes three updates and five attempts; D has only two.
DATA_FLOPS=$(python - "$OUT" "$CFG" <<'PYSUM'
import sys, math
from pathlib import Path
from tikmix_d14_native_final import plan
out=Path(sys.argv[1]); cfg=plan.read(sys.argv[2])
avg=sum((b-a)*plan.vec(p['sources']) for a,b,p in zip(plan.BOUNDARIES,plan.BOUNDARIES[1:],cfg['schedule']))/plan.STEPS
assert all(plan.weights(plan.vec(p['sources']))==plan.weights(plan.REFERENCE) for p in cfg['schedule'][:2])
reports=[plan.read(out/f'influence_{s:06d}.json') for s in (2471,3459)]
accounts=[plan.read(p) for p in sorted(out.glob('attempts/*/report.json.account.json'))]
def cost(r): return r['gradient_flops_estimate']+r['curvature_flops_estimate_rough']
total=sum(map(cost,accounts)); selected=sum(map(cost,reports))
assert len(accounts)>=2 and math.isfinite(total) and total+1>=selected>0
plan.write(out/'mixture.json',cfg)
plan.write(out/'summary.json',{'scheduled_average':plan.weights(avg),'data_flops_estimate':total,'selected_method_flops_estimate':selected,'accounted_attempts':accounts,'boundaries':list(plan.BOUNDARIES),'adaptation_steps':[2471,3459],'sft_recipe':plan.RECIPE,'ablation':'Delayed first adaptation: fixed 70/30 through step 2471, same guarded objective as A thereafter.','inherited_data_flops_estimate':0,'note':'Approximate completed gradient/HVP FLOPs including recorded failed attempts; shared static prefix counted in training budget.'})
print(f'{total:.17g}')
PYSUM
)
echo "Estimated C_data (two live updates and recorded failed attempts): $DATA_FLOPS"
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
echo "Completed $TAG"
