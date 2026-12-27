#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -p pelle
#SBATCH -t 00:15:00
#SBATCH -J nmt-check
#SBATCH -o ../mt_oil_no_runs/slurm_logs/check-%j.log

set -e

# Step 1: Share the Pelle environment with the training scripts.
export PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_ROOT"
test -f config.yaml
storage="${MT_OIL_STORAGE:-/gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$storage/conda_envs/mt26"
export HF_CACHE_DIR="$storage/hf_cache"
export MT_OIL_MODEL_CACHE="$HF_CACHE_DIR"
export HF_HOME="$HF_CACHE_DIR"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_CACHE_DIR"
export HF_DATASETS_CACHE="$HF_CACHE_DIR"
export TORCH_HOME="$HF_CACHE_DIR"

# Sourcing this file prepares the environment only.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

# Step 2: Keep both checks offline. Only --gpu loads real weights for training.
if [[ $# -eq 0 ]]; then
    set -- lora
fi
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
if [[ "$1" == "--gpu" ]]; then
    exec python -u -B ci/check.py "$@"
fi
python -B ci/check.py --offline "$@"

# Step 3: Tiny synthetic models do not use the real Pelle snapshots.
env -u MT_OIL_MODEL_CACHE python -B -m unittest discover -s tests -p test_experiments.py
echo "Pelle CPU smoke test passed: $*"
