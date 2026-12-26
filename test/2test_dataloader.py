import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager


if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    train, val, test = DataManager(config).load_splits()
    print("split sizes:", len(train), len(val), len(test))
    print("train first sample:", ascii(train[0]))
