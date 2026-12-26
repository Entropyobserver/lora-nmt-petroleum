#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 04:00:00
#SBATCH --array=0-26
#SBATCH -J exp1_scaling
#SBATCH -o ../mt_oil_no_runs/slurm_logs/exp1-%A_%a.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/exp1-%A_%a.err

# Step 1: Prepare a separate cache for each array task.
set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"
export HF_DATASETS_CACHE="$HF_CACHE_DIR/cache_${SLURM_ARRAY_TASK_ID}"

# Step 2: Train one size and seed. Collect results after the array finishes.
python "$PROJECT_ROOT/experiments/lora/a_data_scaling.py" --job_id "$SLURM_ARRAY_TASK_ID"
