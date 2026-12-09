#!/bin/bash
#SBATCH --job-name=curriculum_d6
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=60
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/curriculum/slurm_%j.out
#SBATCH --error=results/curriculum/slurm_%j.err

set -e

cd "$SLURM_SUBMIT_DIR"

nvidia-smi

bash runs/tikmix_test.sh