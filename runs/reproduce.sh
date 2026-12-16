#!/bin/bash

#SBATCH --job-name=reproduce
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/reproduction/reproduce-%j.log

set -e

export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat_repro_$SLURM_JOB_ID"
export NPROC=1

bash runs/experiment.sh
