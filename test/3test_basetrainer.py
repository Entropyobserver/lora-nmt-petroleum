import sys
import tempfile
from pathlib import Path

import yaml
from transformers import set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager
from scripts.model.full_trainer import FullTrainer


if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = config["project"]["seed"]
    set_seed(seed)
    model = config["model"]
    trainer = FullTrainer(model["pretrained"], model["src_lang"], model["tgt_lang"])
    train, val = DataManager(config).load_train_val()
    print(f"data loaded: train={len(train)}, val={len(val)}")
    trainer.max_length = model["max_length"]
    train_hf, val_hf = trainer.prepare_datasets([train[0]], [val[0]])
    assert len(train_hf) == len(val_hf) == 1
    print("dataset keys:", train_hf.column_names)
    training = config["training"]
    with tempfile.TemporaryDirectory() as output:
        args = trainer.training_args(dict(
            training, output_dir=output, seed=seed,
            learning_rate=training["ft_lr"],
            gradient_accumulation_steps=training["grad_accumulation"],
        ))
        print("training_args OK, lr:", args.learning_rate)
