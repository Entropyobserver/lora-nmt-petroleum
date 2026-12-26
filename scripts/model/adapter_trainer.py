"""NLLB bottleneck adapters for the optional PEFT grid.

Input: a translation backbone and a reduction factor.
Output: a frozen NLLB model with trainable post-FFN residual adapters.
"""

import torch
from torch import nn
from transformers import M2M100ForConditionalGeneration

from scripts.model.base_trainer import BaseTrainer


ADAPTER_TYPE = "nllb_post_ffn_v1"


def apply_adapter(layer, inputs, outputs):
    """Update hidden states while preserving attention and cache outputs."""
    hidden = outputs[0]
    update = layer.adapter(hidden.to(layer.adapter[0].weight.dtype))
    return (hidden + update.to(hidden.dtype), *outputs[1:])


class NllbAdapterModel(M2M100ForConditionalGeneration):
    """Rebuild the bottlenecks before loading a saved translation checkpoint."""

    def __init__(self, config):
        super().__init__(config)
        if getattr(config, "adapter_type", None) == ADAPTER_TYPE:
            self.add_bottlenecks(config.reduction_factor)

    def add_bottlenecks(self, reduction_factor):
        # Step 1: Record the architecture for from_pretrained().
        width = self.config.d_model
        if type(reduction_factor) is not int or not 1 <= reduction_factor <= width:
            raise ValueError(f"Invalid reduction factor: {reduction_factor}")
        self.config.adapter_type = ADAPTER_TYPE
        self.config.reduction_factor = reduction_factor

        # Step 2: Start with an identity residual after each encoder and decoder FFN.
        inner = width // reduction_factor
        for stack in (self.model.encoder, self.model.decoder):
            for layer in stack.layers:
                layer.adapter = nn.Sequential(
                    nn.Linear(width, inner), nn.ReLU(), nn.Linear(inner, width),
                ).to(layer.fc2.weight.device)
                nn.init.zeros_(layer.adapter[-1].weight)
                nn.init.zeros_(layer.adapter[-1].bias)
                layer.register_forward_hook(apply_adapter)


class AdapterTrainer(BaseTrainer):
    """Keep the original NLLB generation head. AdapterHub does not map M2M100."""

    def setup_model(self, reduction_factor=16, adapter_type=ADAPTER_TYPE, **kwargs):
        # Step 1: Load and freeze the original translation model.
        if adapter_type != ADAPTER_TYPE:
            raise ValueError(f"Unknown NLLB adapter: {adapter_type}")
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = NllbAdapterModel.from_pretrained(self.model_name, torch_dtype=dtype, device_map="auto")
        model.requires_grad_(False)

        # Step 2: Only the new FP32 bottlenecks receive optimizer updates.
        model.add_bottlenecks(reduction_factor)
        return model
