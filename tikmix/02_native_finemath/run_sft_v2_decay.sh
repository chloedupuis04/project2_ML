#!/bin/bash
#SBATCH --job-name=tikmix_sft_v2_decay
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-4%2
#SBATCH --output=results/tikmix/d14_sft_v2_decay/slurm/%A_%a.out
#SBATCH --error=results/tikmix/d14_sft_v2_decay/slurm/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat_tikmix_final"

TAGS=(
    d14_tikmix_native_final_seed42
    d14_tikmix_native_final_seed123
    d14_tikmix_native_free_seed42
    d14_tikmix_native_late_seed42
    d14_tikmix_static_control_seed42
)
NAMES=(run_A run_B run_C run_D static70)
OLD_DIRS=(seed42 seed123 runC_free_seed42 runD_late_seed42 static70_seed42)

ID="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
[[ "$ID" =~ ^[0-4]$ ]] || { echo "Invalid array task $ID"; exit 1; }
TAG="${TAGS[$ID]}"
NAME="${NAMES[$ID]}"
NEW_TAG="${TAG}_sft_v2_decay"
# Use the ordinary prepared TinyGSM source (21k), not tinygsm100k.
RECIPE='gsm8k:4,mbpp:8,tinygsm:0.5,smoltalk:0'

OUT="results/tikmix/d14_sft_v2_decay/$NAME"
BASE="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
NEW_SFT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$NEW_TAG"
OLD_EVAL="results/tikmix/d14_native_final/${OLD_DIRS[$ID]}/eval.json"

for SOURCE in gsm8k mbpp tinygsm; do
    for FILE in train.jsonl manifest.json; do
        test -s "$NANOCHAT_BASE_DIR/data/sft/$SOURCE/$FILE" || {
            echo "Missing prepared source file: $SOURCE/$FILE"; exit 1;
        }
    done
done

for FILE in model_004936.pt optim_004936_rank0.pt meta_004936.json; do
    test -s "$BASE/$FILE" || {
        echo "Missing checkpoint file: $BASE/$FILE"; exit 1;
    }
done
test -s "$OLD_EVAL" || { echo "Missing original evaluation: $OLD_EVAL"; exit 1; }
if [[ -e "$NEW_SFT" || -e "$OUT" ]]; then
    echo "Experiment already exists. Refusing to overwrite."
    exit 1
fi
# Atomically claim the result directory before starting.
mkdir "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "Run: $NAME"
echo "Base model: $TAG"
echo "New SFT model: $NEW_TAG"
echo "SFT mixture: $RECIPE"
printf '%s\n' "$RECIPE" > "$OUT/sft_recipe.txt"
git rev-parse HEAD > "$OUT/git_commit.txt"

DATA_FLOPS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["budget"]["data_flops"])' "$OLD_EVAL")

# Start from pretraining, not from any existing SFT checkpoint.
python -m scripts.chat_sft \
    --device-type cuda \
    --source base \
    --model-tag "$TAG" \
    --model-step 4936 \
    --output-tag "$NEW_TAG" \
    --mixture "$RECIPE" \
    --num-iterations 16 \
    --batch-size 512 \
    --device-batch-size 16 \
    --val-every 0 \
    --save-every 16 \
    --run dummy

python - "$NEW_SFT" "$OUT" "$RECIPE" <<'PY'
import json
import sys
import shutil
from pathlib import Path

sft, out = map(Path, sys.argv[1:3])
recipe = sys.argv[3]
files = sorted(sft.glob("meta_*.json"))
assert files, "Missing SFT metadata"
m = json.loads(files[-1].read_text())
assert m["user_config"]["mixture"] == recipe
assert (sft / f"model_{m['step']:06d}.pt").stat().st_size > 0
assert m["compute_ledger"]["train_flops"] <= 3e18
shutil.copyfile(files[-1], out / "sft_meta.json")
print("Actual SFT iterations:", m["step"])
print("Training FLOPs:", m["compute_ledger"]["train_flops"])
PY

python -m scripts.evaluate \
    --model "sft:$NEW_TAG" \
    --data-flops "$DATA_FLOPS" \
    --output "$OUT/eval.json" \
    --save-outputs "$OUT/eval_outputs.jsonl"

python - "$OUT/eval.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["budget"]["total_flops"] <= 3e18
print("Final score:", m["summary"]["final_score"])
PY
touch "$OUT/completed.done"
echo "Completed $NAME"
