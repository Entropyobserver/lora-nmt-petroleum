#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 48:00:00
#SBATCH -J compare_lora
#SBATCH -o logs/compare_lora_%j.out
#SBATCH -e logs/compare_lora_%j.err

set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

python "$PROJECT_ROOT/experiments/lora/e_lora_vs_ft.py" --method lora
