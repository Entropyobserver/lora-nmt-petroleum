#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 12:00:00
#SBATCH -J peft_robustness
#SBATCH --array=0-11
#SBATCH -o ../mt_oil_no_runs/slurm_logs/%x-%A_%a.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/%x-%A_%a.err

# Step 1: Use the shared environment and cache locations.
set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

# Step 2: Keep M2M100 as the default. Pass opus for the Marian grid.
python "$PROJECT_ROOT/experiments/peft/c_robustness.py" --backbone "${1:-m2m100}" --job-id "$SLURM_ARRAY_TASK_ID"
