#!/bin/bash
#SBATCH --job-name=tikmix_test
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/tikmix/slurm_%j.out
#SBATCH --error=results/tikmix/slurm_%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

nvidia-smi

bash runs/tikmix_test.sh