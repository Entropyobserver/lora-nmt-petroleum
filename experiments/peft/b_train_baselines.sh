#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -M pelle
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -t 12:00:00
#SBATCH -J peft_anchor
#SBATCH -o ../mt_oil_no_runs/slurm_logs/%x-%A_%a.out
#SBATCH -e ../mt_oil_no_runs/slurm_logs/%x-%A_%a.err

# Step 1: Use the shared environment and cache locations.
set -e
source "${SLURM_SUBMIT_DIR:-$PWD}/ci/smoke.sh"

# Step 2: Keep the old positional baseline and seed, or forward named options.
if [[ "${1:-}" == --* ]]; then
    exec python "$PROJECT_ROOT/experiments/peft/b_train_baselines.py" "$@"
fi
args=(--baseline "${1:-zero_shot}")
if (( $# )); then shift; fi
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    args+=(--seed "$1")
    shift
fi
python "$PROJECT_ROOT/experiments/peft/b_train_baselines.py" "${args[@]}" "$@"
