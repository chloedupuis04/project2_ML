#!/bin/bash
#SBATCH --job-name=tikmix_test
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=results/static_opt/slurm_%j.out
#SBATCH --error=results/static_opt/slurm_%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

nvidia-smi

#!/bin/bash
set -e
set -o pipefail

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"

NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
NUM_ITERATIONS="${NUM_ITERATIONS:-3000}"

# Use existing Python environment
source .venv/bin/activate

mkdir -p results/static_opt

# GPU configuration — same as baseline
if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"
    SEP="--"
else
    LAUNCH="python -u -m"
    SEP=""
fi

# Reuse existing datasets and tokenizer
# python -m scripts.prepare_data --config configs/data/curriculum.json  # build everything a config declares
python -m scripts.prepare_data --list # data already loaded

# One controlled experiment
for EXP in Static_opt
do
    TAG="d${DEPTH:-6}_vf_${EXP}"

    echo "Starting ${EXP}: $(date)"

    # PRETRAINING — curriculum implementation
    $LAUNCH scripts.base_train_curriculum $SEP \
        --depth="${DEPTH:-6}" \
        --max-seq-len=1024 \
        --window-pattern=L \
        --num-iterations=$NUM_ITERATIONS \
        --device-batch-size=32 \
        --mixture=configs/mixtures/${EXP}.json \
        --model-tag=$TAG \
        --save-every=250 \
        --run=$WANDB_RUN \
        2>&1 | tee results/static_opt/${TAG}_pretrain.log

    # SFT — identical to baseline
    $LAUNCH scripts.chat_sft $SEP \
        --model-tag=$TAG \
        --output-tag=$TAG \
        --mixture="gsm8k:8,mbpp:8,tinygsm:1,smoltalk:0" \
        --device-batch-size=32 \
        --val-every=0 \
        --save-every=250 \
        --run=$WANDB_RUN \
        2>&1 | tee results/static_opt/${TAG}_sft.log

    # EVALUATION — identical to baseline
    $LAUNCH scripts.evaluate $SEP \
        --model sft:$TAG \
        --output results/static_opt/${TAG}.json \
        2>&1 | tee results/static_opt/${TAG}_eval.log

    echo "Finished ${EXP}: $(date)"
done