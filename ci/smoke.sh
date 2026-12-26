#!/bin/bash -l
#SBATCH -A uppmax2026-1-123
#SBATCH -p pelle
#SBATCH -t 00:15:00
#SBATCH -J nmt-check
#SBATCH -o logs/check-%j.log

set -e

# Step 1: Share the Pelle environment with the training scripts.
export PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$PROJECT_ROOT"
test -f config.yaml
storage="${MT_OIL_STORAGE:-/gorilla/proj/uppmax2026-1-123/uppmax2026-1-123/private/yaxj1}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$storage/conda_envs/mt_old_clone"
export HF_CACHE_DIR="$storage/hf_cache"
export HF_HOME="$HF_CACHE_DIR"
export TRANSFORMERS_CACHE="$HF_CACHE_DIR"
export HF_DATASETS_CACHE="$HF_CACHE_DIR"
export TORCH_HOME="$HF_CACHE_DIR"

# Sourcing this file prepares the environment only.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

# Step 2: Run offline CPU checks only when launched directly.
study=${1:-lora}
if [[ "$study" != lora && "$study" != peft ]]; then
    echo "Usage: sbatch ci/smoke.sh [lora|peft]" >&2
    exit 2
fi
export OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
python -B ci/check.py

# Step 3: Check the real inputs and cached checkpoints without loading GPU weights.
python -B - "$study" <<'PY'
import sys
from pathlib import Path

import optuna
import peft
import transformers
from transformers import AutoConfig, AutoTokenizer
from transformers.utils.hub import cached_file
from experiments.peft.peft_config import BACKBONES, read_config
from scripts.data.data_loader import DataManager
from scripts.data.dataset import TranslationDataset
from scripts.evaluation.base_evaluator import BaseEvaluator
from scripts.evaluation.terminology_metrics import load_term_pairs

cfg = read_config()
train, val, test = DataManager(cfg).load_splits(include_test=True)
sample = train.subset(100, seed=42)
assert len(sample) == 100 and sample.samples == train.subset(100, seed=42).samples
print("NPD:", len(train), len(val), len(test))
print("Transformers:", transformers.__version__, "PEFT:", peft.__version__)
models = ["nllb"]
if sys.argv[1] == "peft":
    models = list(BACKBONES)
    data = Path(cfg["paths"]["data_dir"])
    external = TranslationDataset.from_file(data / cfg["evaluation"]["equinor"],
                                            cfg["model"]["src_lang"], cfg["model"]["tgt_lang"])
    terms = load_term_pairs(data / cfg["evaluation"]["glossary"])
    assert external and terms, "Missing Equinor sentences or glossary entries"
    assert all(row.source and row.target and (row.metadata or {}).get("en_doc_id") is not None
               for row in external.samples), "Invalid Equinor document mapping"
    print("Equinor:", len(external), "Glossary:", len(terms))

for name in models:
    model = cfg[BACKBONES[name].config_key]
    repo = model["pretrained"]
    AutoConfig.from_pretrained(repo, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    if name == "opus":
        assert f">>{model['tgt_lang']}<<" in tokenizer.supported_language_codes
    weights = ("model.safetensors", "pytorch_model.bin")
    if not any(cached_file(repo, file, local_files_only=True, _raise_exceptions_for_missing_entries=False)
               for file in weights):
        raise FileNotFoundError(f"Missing cached weights for {repo}")
    print("Cached:", repo)
BaseEvaluator(use_comet=False)
PY
python -B -m unittest discover -s tests -p test_experiments.py
echo "Pelle CPU smoke test passed: $study"
