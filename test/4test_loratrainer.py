import sys
import tempfile
from pathlib import Path

import yaml
from transformers import set_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager
from scripts.model.lora_trainer import LoRATrainer


if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    seed = config["project"]["seed"]
    set_seed(seed)
    model = config["model"]
    trainer = LoRATrainer(model["pretrained"], model["src_lang"], model["tgt_lang"])
    train, val = DataManager(config).load_train_val()
    print(f"data loaded: train={len(train)}, val={len(val)}")
    trainer.setup_model(**config["lora"])
    print("setup_model OK")
    training = config["training"]
    with tempfile.TemporaryDirectory() as output:
        args = trainer.training_args(dict(
            training, output_dir=output, seed=seed,
            learning_rate=training["lr"],
            gradient_accumulation_steps=training["grad_accumulation"],
        ))
        print("training_args OK, lr:", args.learning_rate)
