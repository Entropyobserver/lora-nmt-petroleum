#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -p pelle
#SBATCH -t 00:05:00
#SBATCH -J nmt-check
#SBATCH -o logs/check-%j.log

set -e
cd "${SLURM_SUBMIT_DIR:?Submit from the release directory}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate /gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1/conda_envs/mt_old_clone
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
python -B ci/check.py
python -B - <<'PY'
import yaml
import optuna
import peft
import transformers
from scripts.data.data_loader import DataManager
from scripts.model.lora_trainer import LoRATrainer
from scripts.evaluation.base_evaluator import BaseEvaluator

with open("config.yaml", encoding="utf-8") as f:
    train, val, test = DataManager(yaml.safe_load(f)).load_splits()
sample = train.subset(100, seed=42)
assert len(sample) == 100 and sample.samples == train.subset(100, seed=42).samples
print("Pelle CPU smoke test passed", len(train), len(val), len(test))
PY
