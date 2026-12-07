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

mkdir -p results/curriculum_1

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

# Four controlled experiments
for EXP in A_static B_progressive C_static_control D_matched
do
    TAG="d6_${EXP}"

    echo "Starting ${EXP}: $(date)"

    # PRETRAINING — curriculum implementation
    $LAUNCH scripts.base_train_curriculum $SEP \
        --depth=6 \
        --max-seq-len=1024 \
        --window-pattern=L \
        --num-iterations=$NUM_ITERATIONS \
        --device-batch-size=32 \
        --mixture=configs/mixtures/${EXP}.json \
        --model-tag=$TAG \
        --run=$WANDB_RUN \
        2>&1 | tee results/curriculum_1/${TAG}_pretrain.log

    # SFT — identical to baseline
    $LAUNCH scripts.chat_sft $SEP \
        --model-tag=$TAG \
        --output-tag=$TAG \
        --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
        --device-batch-size=32 \
        --val-every=0 \
        --save-every=25 \
        --run=$WANDB_RUN \
        2>&1 | tee results/curriculum_1/${TAG}_sft.log

    # EVALUATION — identical to baseline
    $LAUNCH scripts.evaluate $SEP \
        --model sft:$TAG \
        --output results/curriculum_1/${TAG}.json \
        2>&1 | tee results/curriculum_1/${TAG}_eval.log

    echo "Finished ${EXP}: $(date)"
done