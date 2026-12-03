#!/bin/bash
set -e
set -o pipefail

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"

source .venv/bin/activate

mkdir -p results/curriculum

for EXP in A_static B_progressive C_static_control D_matched
do
    echo "Starting ${EXP}: $(date)"

    python -u -m scripts.base_train_curriculum \
        --device-type cuda \
        --depth=6 \
        --max-seq-len=1024 \
        --window-pattern=L \
        --num-iterations=1000 \
        --batch-size=256 \
        --device-batch-size=32 \
        --mixture=configs/mixtures/${EXP}.json \
        --model-tag=d6_${EXP} \
        --save-every=250 \
        --run=$WANDB_RUN \
        2>&1 | tee results/curriculum/d6_${EXP}_pretrain.log

    echo "Finished ${EXP}: $(date)"
done