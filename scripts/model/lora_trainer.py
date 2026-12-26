"""LoRA for NLLB, M2M100 and OPUS-MT.

Input: rank, alpha, dropout and attention projections.
Output: a frozen backbone with trainable low-rank adapters.
"""

from peft import LoraConfig, TaskType, get_peft_model

from scripts.model.base_trainer import BaseTrainer, training_defaults


def lora_settings(cfg: dict, run_dir, seed: int, r: int, alpha: int, dropout: float) -> dict:
    """Experiments 2-5 vary three parameters on the same attention projections."""
    settings = training_defaults(cfg, run_dir, seed)
    settings.update(r=r, alpha=alpha, dropout=dropout, target_modules=cfg["lora"]["target_modules"])
    return settings


class LoRATrainer(BaseTrainer):
    """Train low-rank adapters on a frozen translation backbone."""

    default_export = True

    def setup_model(
        self,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.1,
        target_modules: list = None,
        **kwargs,
    ):
        # Step 1: Select the attention projections for this run.
        if target_modules is None:
            target_modules = ["q_proj", "v_proj", "k_proj", "out_proj"]

        base_model = self.load_frozen_backbone()

        # Step 2: Add trainable adapters after freezing the backbone.
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
        )

        return get_peft_model(base_model, lora_config)
