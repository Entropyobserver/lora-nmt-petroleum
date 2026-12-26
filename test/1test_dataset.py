import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data.dataset import TranslationDataset


if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    path = ROOT / config["paths"]["data_dir"] / config["data"]["train"]
    ds = TranslationDataset.from_file(path, config["model"]["src_lang"], config["model"]["tgt_lang"])
    print("length of dataset:", len(ds))
    print("first sample:", ascii(ds[0]))
    print("statistics:", ds.get_statistics())
