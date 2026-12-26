"""PEFT C: Repeat the LoRA grid on M2M100 (default) or OPUS-MT.

Input:
    --backbone m2m100 or opus, with the same LoRA settings and seeds as Step A.
Output:
    exp02_m2m_lora_robustness/ or exp03_opus_lora_robustness/ by configuration and seed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.a_train_peft import main


if __name__ == "__main__":
    # Step 1: Only the backbone and target language signal change.
    main(robustness=True)
