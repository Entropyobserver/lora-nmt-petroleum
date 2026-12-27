#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 48:00:00
#SBATCH -J optuna_en_no
#SBATCH -o ../mt_oil_no_runs/slurm_logs/optuna_en_no_%j.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/optuna_en_no_%j.err

set -e
# Step 1: Choose a stage before loading the training environment.
stage=${1:-all}
if [[ $# -gt 1 || ! "$stage" =~ ^(all|stage1|stage2)$ ]]; then
    echo "Usage: sbatch c_optuna.sh [all|stage1|stage2]" >&2
    exit 2
fi
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

# Step 2: Search only when requested. A failed search stops the job.
if [[ "$stage" != stage2 ]]; then
    python "$PROJECT_ROOT/experiments/lora/c_optuna_stage1.py"
fi

# Step 3: Only an explicit Stage 2 job may reuse completed seeds.
if [[ "$stage" == stage2 ]]; then
    python "$PROJECT_ROOT/experiments/lora/c_optuna_stage2.py" --resume
elif [[ "$stage" == all ]]; then
    python "$PROJECT_ROOT/experiments/lora/c_optuna_stage2.py"
fi
