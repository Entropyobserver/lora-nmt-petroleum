#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 48:00:00
#SBATCH -J compare_lora
#SBATCH -o ../mt_oil_no_runs/slurm_logs/compare_lora_%j.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/compare_lora_%j.err

# Step 1: Load the shared environment.
set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

# Step 2: Optionally pass --resume, keeping this job on LoRA.
python "$PROJECT_ROOT/experiments/lora/e_lora_vs_ft.py" "$@" --method lora
