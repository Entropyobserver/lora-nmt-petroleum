"""Data loading for LoRA and PEFT experiments.

Input: split paths, language codes and an optional training size and seed.
Output: sentence pairs for the requested splits. Only training data is sampled.

Usage:
    load_train_val()               LoRA Experiment 1 and PEFT training.
    search_data()                  LoRA Experiments 2-4: fixed subset and full validation set.
    load_splits(include_test=True) LoRA Experiments 5-6: train, validation and test.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.data.dataset import TranslationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def training_size(cfg: dict, project: Path = PROJECT_ROOT) -> int:
    """Count training pairs for job planning, without loading PyTorch."""
    path = project / cfg["paths"]["data_dir"] / cfg["data"]["train"]
    with path.open(encoding="utf-8") as file:
        if path.suffix.lower() == ".jsonl":
            return sum(bool(line.strip()) for line in file)
        if path.suffix.lower() == ".json":
            pairs = json.load(file)
            if not isinstance(pairs, list):
                raise ValueError(f"Expected a JSON list of training pairs: {path}")
            return len(pairs)
    raise ValueError(f"Unsupported training file: {path}")


def check_inputs(cfg: dict, *, project: Path = PROJECT_ROOT, include_test: bool = False,
                 subset_size: int | None = None) -> None:
    """Validate the requested data before creating a run directory."""
    # Step 1: Training and search jobs do not need the test split.
    data_dir = project / cfg["paths"]["data_dir"]
    splits = ("train", "val", "test") if include_test else ("train", "val")
    for split in splits:
        path = data_dir / cfg["data"][split]
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.stat().st_size:
            raise ValueError(f"Empty split: {path}")

    # Step 2: Reject impossible subsets before sampling without replacement.
    if subset_size is not None:
        available = training_size(cfg, project)
        if type(subset_size) is not int or not 1 <= subset_size <= available:
            raise ValueError(f"Expected a training size from 1 to {available}, got {subset_size!r}")

    # Step 3: Each seed must identify one run.
    seeds = cfg["experiment"]["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct, non-empty training seeds")


class DataManager:
    """Load JSON or JSONL splits and sample only the training data."""

    def __init__(self, config: dict, project: Path = PROJECT_ROOT):
        self.config = config
        self.data_dir = project / config["paths"]["data_dir"]

    def load_train_val(self, train_subset_size: int | None = None, *,
                       seed: int | None = None) -> tuple[TranslationDataset, TranslationDataset]:
        """Load training and validation pairs without opening the test split."""
        return self.load_splits(train_subset_size, include_test=False, seed=seed)

    def search_data(self, size: int, logger) -> tuple[list[dict], list[dict]]:
        """Prepare the fixed training subset and full validation rows once per search."""
        train, val = self.load_train_val(size)
        logger.info("Train: %d | Val: %d", len(train), len(val))
        return train.to_list(), val.to_list()

    def load_splits(self, train_subset_size: int | None = None, reverse: bool = False,
                    *, include_test: bool = True, seed: int | None = None) -> tuple[TranslationDataset, ...]:
        from scripts.data.dataset import TranslationDataset

        # Step 1: Resolve only the requested splits.
        splits = ("train", "val", "test") if include_test else ("train", "val")
        paths = [self.data_dir / self.config["data"][split] for split in splits]
        src_lang = self.config["model"]["src_lang"]
        tgt_lang = self.config["model"]["tgt_lang"]

        if reverse:
            src_lang, tgt_lang = tgt_lang, src_lang

        # Step 2: Keep sentence pairs aligned when reversing the direction.
        datasets = []
        for path in paths:
            ds = TranslationDataset.from_file(path, src_lang=src_lang, tgt_lang=tgt_lang)
            if not ds:
                raise ValueError(f"Empty split: {path}")
            if reverse:
                for sample in ds.samples:
                    sample.source, sample.target = sample.target, sample.source
            datasets.append(ds)

        # Step 3: Sample only the training split.
        # LoRA Experiments 2-4 use project.seed (42) to fix the subset for each size.
        # PEFT passes the job seed so all methods see the same pairs for that seed.
        if train_subset_size is not None:
            if seed is None:
                seed = self.config["project"]["seed"]
            datasets[0] = datasets[0].subset(train_subset_size, seed=seed)
        return tuple(datasets)
