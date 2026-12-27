"""Fine-tune existing parameters without adding modules.

Input: pretrained translation model and shared training settings.
Output: a translation model with all parameters or only selected biases trainable.
"""

import torch
from transformers import AutoModelForSeq2SeqLM

from scripts.model.base_trainer import BaseTrainer


def load_fp32_backbone(model_name):
    """Keep FP32 weights for full updates and BitFit bias updates."""
    return AutoModelForSeq2SeqLM.from_pretrained(
        model_name, torch_dtype=torch.float32, device_map="auto",
    )


class FullTrainer(BaseTrainer):
    """FP32 baseline shared by LoRA Experiment 6 and the PEFT study."""

    def setup_model(self, **kwargs):
        # Step 1: Use FP32 for stability during full fine-tuning.
        model = load_fp32_backbone(self.model_name)

        # Step 2: Update the entire backbone, not an adapter.
        model.requires_grad_(True)
        return model

    def training_args(self, config):
        return super().training_args({**config, "fp16": False})


class BitFitTrainer(BaseTrainer):
    """Train attention projection biases or every bias in NLLB."""

    def setup_model(self, bias_scope: str, **kwargs):
        # Step 1: Keep FP32 parameters for AMP updates and generation outside autocast.
        if bias_scope not in ("attention", "all"):
            raise ValueError(f"Unknown BitFit scope: {bias_scope}")
        model = load_fp32_backbone(self.model_name)

        # Step 2: Include decoder cross-attention, but not attention layer norms.
        model.requires_grad_(False)
        for name, parameter in model.named_parameters():
            attention = ".self_attn." in name or ".encoder_attn." in name
            if name.endswith(".bias") and (bias_scope == "all" or attention):
                parameter.requires_grad_(True)
        if not any(p.requires_grad for p in model.parameters()):
            raise ValueError(f"No {bias_scope} biases found in {self.model_name}")
        return model
