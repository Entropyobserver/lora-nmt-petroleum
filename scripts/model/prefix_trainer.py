"""Prefix-Tuning for the PEFT grid.

Input: number of virtual tokens.
Output: a frozen backbone with a trainable prefix.
"""

import peft
import transformers
from packaging.version import Version
from peft import PrefixTuningConfig, TaskType, get_peft_model

from scripts.model.base_trainer import BaseTrainer


class PrefixTrainer(BaseTrainer):
    """Prefix-Tuning baseline for seq2seq translation."""

    def setup_model(self, num_virtual_tokens: int = 30, **kwargs):
        # Step 1: Older PEFT code reads DynamicCache.key_cache even with use_cache=False.
        if Version(transformers.__version__) >= Version("4.56") and Version(peft.__version__) < Version("0.19.1"):
            raise RuntimeError(
                f"Prefix-Tuning: peft {peft.__version__}, transformers {transformers.__version__}. "
                "Use peft==0.19.1 and transformers==4.57.6 from Environment.yml."
            )

        # Step 2: Add a trainable prefix. BaseTrainer applies the configured cache policy.
        base_model = self.load_frozen_backbone()
        prefix_config = PrefixTuningConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            num_virtual_tokens=num_virtual_tokens,
        )
        return get_peft_model(base_model, prefix_config)
