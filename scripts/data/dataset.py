"""Translation data for LoRA and PEFT.

Input: JSON or JSONL sentence pairs with optional metadata.
Output: ordered samples or a reproducible subset without replacement.
"""

import json
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

from torch.utils.data import Dataset


@dataclass
class TranslationSample:
    source: str
    target: str
    metadata: Optional[Dict] = None

    @classmethod
    def from_dict(cls, row: dict):
        return cls(row["source"], row["target"], row.get("metadata"))

    def to_dict(self) -> Dict:
        return {
            "source": self.source,
            "target": self.target,
            "metadata": self.metadata or {},
        }


class TranslationDataset(Dataset):
    def __init__(
        self,
        samples: List[TranslationSample],
        src_lang: str = "eng_Latn",
        tgt_lang: str = "nob_Latn",
    ):
        self.samples = samples
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        return self.samples[idx].to_dict()

    def to_list(self) -> list[dict]:
        """Return sentence pairs in their original order for the trainer."""
        return [sample.to_dict() for sample in self.samples]

    @classmethod
    def from_json(
        cls,
        path: Path,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "nob_Latn",
    ) -> "TranslationDataset":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        samples = [TranslationSample.from_dict(row) for row in data]
        return cls(samples, src_lang=src_lang, tgt_lang=tgt_lang)

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "nob_Latn",
    ) -> "TranslationDataset":
        with open(path, encoding="utf-8") as file:
            samples = [TranslationSample.from_dict(json.loads(line)) for line in file if line.strip()]
        return cls(samples, src_lang=src_lang, tgt_lang=tgt_lang)

    @classmethod
    def from_file(
        cls,
        path: Path,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "nob_Latn",
    ) -> "TranslationDataset":
        suffix = path.suffix.lower()

        if suffix == ".json":
            return cls.from_json(path, src_lang=src_lang, tgt_lang=tgt_lang)

        if suffix == ".jsonl":
            return cls.from_jsonl(path, src_lang=src_lang, tgt_lang=tgt_lang)

        raise ValueError(f"Unsupported dataset file format: {path}")

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_list(), f, ensure_ascii=False, indent=2)

    def to_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            for sample in self.samples:
                f.write(
                    json.dumps(sample.to_dict(), ensure_ascii=False) + "\n"
                )

    def subset(self, size: int, seed: int = 42) -> "TranslationDataset":
        """Sample without replacement. Never silently shorten a requested run."""
        if type(size) is not int or not 1 <= size <= len(self):
            raise ValueError(f"Expected a training size from 1 to {len(self)}, got {size!r}")
        if size == len(self):
            return self

        # Step 1: Draw indices without changing the model's random state.
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(self.samples)), size))

        # Step 2: Restore file order within the sampled subset.
        return TranslationDataset(
            [self.samples[i] for i in indices],
            src_lang=self.src_lang,
            tgt_lang=self.tgt_lang,
        )

    def get_statistics(self) -> Dict:
        if not self.samples:
            return {
                "total": 0,
                "avg_source_length": 0,
                "avg_target_length": 0,
                "max_source_length": 0,
                "max_target_length": 0,
            }

        src_lengths = [len(sample.source.split()) for sample in self.samples]
        tgt_lengths = [len(sample.target.split()) for sample in self.samples]

        return {
            "total": len(self.samples),
            "avg_source_length": sum(src_lengths) / len(src_lengths),
            "avg_target_length": sum(tgt_lengths) / len(tgt_lengths),
            "max_source_length": max(src_lengths),
            "max_target_length": max(tgt_lengths),
        }
