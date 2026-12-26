"""PEFT B: Evaluate a frozen translation model or fully fine-tune NLLB.

Input:
    Baseline name and seed. Only full fine-tuning uses train and validation.
Output:
    NLLB baselines under exp00_anchor_baselines/. Other frozen models
    use zero_shot/ inside their respective robustness directories.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.a_train_peft import run_job
from experiments.peft.peft_config import BACKBONES, BASELINES, read_config


def parse_args(seeds):
    """Check that the requested baseline, backbone and seed belong together."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=["zero_shot", "full_ft"], required=True)
    parser.add_argument("--backbone", choices=BACKBONES, default="nllb")
    parser.add_argument("--seed", type=int, choices=seeds, help="Run just one configured seed")
    parser.add_argument("--comet", action="store_true")
    args = parser.parse_args()

    if args.baseline == "full_ft" and args.backbone != "nllb":
        parser.error("Only NLLB has a full fine-tuning baseline")
    if args.baseline == "zero_shot" and args.seed not in (None, seeds[0]):
        parser.error(f"Zero-shot runs once with seed {seeds[0]}")
    return args


def main():
    # Step 1: Read the study settings and select a baseline.
    cfg = read_config()
    seeds = cfg["experiment"]["seeds"]
    args = parse_args(seeds)

    # Step 2: Evaluate the frozen model once, without training.
    if args.baseline == "zero_shot":
        folder = BASELINES if args.backbone == "nllb" else BACKBONES[args.backbone].folder
        job = dict(method="zero_shot", seed=seeds[0], parameters={})
        run_job(cfg, job, folder, comet=args.comet)
        return

    # Step 3: Fully fine-tune NLLB for one seed or all configured seeds.
    lr = cfg["baselines"]["full_ft"]["lr"]
    if args.seed is not None:
        seeds = [args.seed]
    for seed in seeds:
        job = dict(method="full_ft", seed=seed, parameters={"learning_rate": lr})
        run_job(cfg, job, BASELINES, comet=args.comet)


if __name__ == "__main__":
    main()
