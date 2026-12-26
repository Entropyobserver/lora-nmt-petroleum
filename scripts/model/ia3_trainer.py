"""IA3 for the PEFT grid.

Input: target projections and optional feed-forward layers.
Output: a frozen backbone with trainable activation scales.
"""

from peft import IA3Config, TaskType, get_peft_model

from scripts.model.base_trainer import BaseTrainer


class IA3Trainer(BaseTrainer):
    """IA3 baseline for seq2seq translation.

    IA3 learns multiplicative vectors over selected activations. In this project
    we use target-module scope as the capacity axis and learning rate as the
    magnitude axis.
    """

    def setup_model(
        self,
        target_modules: list = None,
        feedforward_modules: list = None,
        **kwargs,
    ):
        # Step 1: Choose which projections to scale.
        # For attention only, target k_proj and v_proj and set feedforward_modules=[].
        if target_modules is None:
            target_modules = ["k_proj", "v_proj", "fc2"]
        if feedforward_modules is None:
            feedforward_modules = ["fc2"]

        base_model = self.load_frozen_backbone()

        # Step 2: Attach scaling vectors to the selected modules.
        ia3_config = IA3Config(
            task_type=TaskType.SEQ_2_SEQ_LM,
            target_modules=target_modules,
            feedforward_modules=feedforward_modules,
        )
        return get_peft_model(base_model, ia3_config)
