#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 12:00:00
#SBATCH -J peft_grid
#SBATCH --array=0-11
#SBATCH -o ../mt_oil_no_runs/slurm_logs/%x-%A_%a.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/%x-%A_%a.err

# Step 1: Use the shared environment and cache locations.
set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

# Step 2: Let Python resolve the configuration and seed.
python "$PROJECT_ROOT/experiments/peft/a_train_peft.py" --method "${1:?Specify lora, prefix, ia3, bitfit or adapter}" --job-id "$SLURM_ARRAY_TASK_ID"
