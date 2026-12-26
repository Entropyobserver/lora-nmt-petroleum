"""Experiment 5: Final evaluation

Input:
    Experiment 4's best_config.json or an explicit rank, alpha and dropout.
    Train a fresh model on the full training split for each seed. Validation
    selects the checkpoint; the test split is used only after training.

Output under exp5_final_eval/:
    seed_{seed}/training/    Adapter and training cost
    seed_{seed}/evaluation/  Generation and scoring cost
    seed_{seed}/             results.json and test_predictions.json
    all_results.csv, all_results.json  Scores across seeds
"""

import argparse
import sys
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiment import (
    experiment_dir, get_logger, read_config, read_json, run_root, save_run_table, write_json,
)
from scripts.runtime_cost import finish_cost, log_cost, start_cost
from scripts.model.lora_trainer import LoRATrainer, lora_settings
from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import BaseEvaluator, check_bleu, get_texts, translate_and_score


# Select the LoRA configuration

def load_best_config(cfg: dict, r, alpha, dropout, logger) -> tuple:
    """Use the Stage 2 winner unless all three parameters are provided."""
    supplied = (r, alpha, dropout)
    if all(v is None for v in supplied):
        path = run_root(cfg) / "exp4_optuna_stage2" / "best_config.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Run Stage 2 or specify --r --alpha --dropout.")
        best = read_json(path)
        check_bleu(best["val_bleu_mean"])
        r, alpha, dropout = best["r"], best["alpha"], best["dropout"]
        logger.info("Using Stage 2 winner from %s", path)
    elif any(v is None for v in supplied):
        raise ValueError("Supply all of --r --alpha --dropout or none")
    if r <= 0 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid LoRA configuration")
    return r, alpha, dropout


def build_train_config(cfg: dict, r: int, alpha: int, dropout: float, seed: int, seed_dir: Path) -> dict:
    """Train the chosen adapter on all examples and keep two checkpoints."""
    settings = lora_settings(cfg, seed_dir, seed, r, alpha, dropout)
    settings["save_total_limit"] = 2
    return settings


# Training and test evaluation

def run_one_seed(seed, lora, cfg, data, evaluator, output_dir: Path, logger) -> dict:
    """Fit on the full training split and save translations for later error analysis."""

    # Step 1: Keep predictions and scores separate for each seed.
    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)

    # Step 2: Start a fresh adapter with the selected LoRA settings.
    r, alpha, dropout = lora
    trainer = LoRATrainer.from_config(cfg)
    train_config = build_train_config(cfg, r, alpha, dropout, seed, seed_dir)

    # Step 3: Train on the full training split. Validation selects the checkpoint.
    train_data, val_data, test_ds, texts = data
    train_result = trainer.train(train_data, val_data, train_config)
    log_cost(logger, train_result["cost"])
    logger.info(f"val BLEU={train_result['bleu']:.4f}  chrF={train_result['chrf']:.2f}")

    # Step 4: Translate and score the test split, including COMET when available.
    evaluation = start_cost()
    test_metrics, test_preds = translate_and_score(
        trainer, train_result["model"], test_ds, train_config, evaluator, texts
    )
    sources, references = texts
    comet = test_metrics.get("comet")
    if comet is None:
        logger.warning("COMET unavailable for seed %s; retaining predictions, BLEU and chrF", seed)
    logger.info("test BLEU=%.4f chrF=%.2f COMET=%s", test_metrics["bleu"], test_metrics["chrf"], comet)

    # Step 5: Save scores and aligned sentence pairs for error analysis.
    metrics = {
        "seed": seed,
        "configuration": {"r": r, "alpha": alpha, "dropout": dropout},
        "val_bleu": train_result["bleu"],
        "val_chrf": train_result["chrf"],
        "val_loss": train_result["loss"],
        "test_bleu": test_metrics["bleu"],
        "test_chrf": test_metrics["chrf"],
        "test_comet": comet,
        "comet_status": test_metrics.get("comet_status", "ok" if comet is not None else "unavailable"),
        "dataset_sizes": {"train": len(train_data), "val": len(val_data), "test": len(sources)},
    }

    write_json(seed_dir / "results.json", metrics)

    predictions = [
        {"source": source, "prediction": prediction, "reference": reference}
        for source, prediction, reference in zip(sources, test_preds, references, strict=True)
    ]
    with (seed_dir / "test_predictions.json").open("w", encoding="utf-8") as file:
        json.dump(predictions, file, ensure_ascii=False, indent=2)

    evaluation_cost = finish_cost(
        evaluation,
        seed_dir / "evaluation" / "cost.json",
        scope="test_generation_metrics_and_prediction_save",
        time_key="evaluation_wall_seconds",
        seed=seed,
        sample_count=len(sources),
        use_comet=comet is not None,
        test_comet=comet,
        test_bleu=metrics["test_bleu"],
        test_chrf=metrics["test_chrf"],
    )
    log_cost(logger, evaluation_cost)
    return metrics


# Scores across seeds

def save_report(results: list, output_dir: Path, logger) -> None:
    """Save each seed and log the test scores across successful runs."""
    # Step 1: Keep all seeds, including runs without COMET.
    df = save_run_table(results, output_dir, "all_results")

    # Step 2: Report the mean and sample standard deviation for available metrics.
    metrics = [("test_bleu", "BLEU: ", 4), ("test_chrf", "chrF: ", 2), ("test_comet", "COMET:", 4)]
    for metric, label, digits in metrics:
        if metric in df and df[metric].notna().any():
            mean, std = df[metric].agg(["mean", "std"])
            logger.info(f"Test {label} {mean:.{digits}f} ± {std:.{digits}f}")

    logger.info(f"Results saved to {output_dir}")


def evaluate_seeds(cfg: dict, output_dir: Path, lora: tuple, logger) -> list[dict]:
    """Use the same splits and evaluator for each independently trained model."""
    logger.info("LoRA: r=%s, alpha=%s, dropout=%s", *lora)

    train_ds, val_ds, test_ds = DataManager(cfg).load_splits(include_test=True)
    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    evaluator = BaseEvaluator(use_comet=True)
    data = train_ds.to_list(), val_ds.to_list(), test_ds, get_texts(test_ds)
    seeds = cfg["experiment"]["seeds"]
    logger.info(f"Seeds: {seeds}")

    results = []
    for seed in seeds:
        logger.info(f"\n[Seed {seed}]")
        results.append(run_one_seed(seed, lora, cfg, data, evaluator, output_dir, logger))
    return results


# Main workflow

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--r", type=int)
    parser.add_argument("--alpha", type=int)
    parser.add_argument("--dropout", type=float)
    return parser.parse_args()


def main() -> None:
    # Step 1: Load the experiment settings.
    args = parse_args()
    cfg = read_config(ROOT)

    # Step 2: Use the Stage 2 winner or a complete command-line override.
    check_inputs(cfg, include_test=True)
    lora = load_best_config(cfg, args.r, args.alpha, args.dropout, logging.getLogger(__name__))

    # Step 3: Train a fresh model for each seed and evaluate it on the test set.
    output_dir = experiment_dir(cfg, "exp5_final_eval")
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 5: FINAL EVALUATION")
    results = evaluate_seeds(cfg, output_dir, lora, logger)

    # Step 4: Report test scores across seeds.
    logger.info("SUMMARY")
    save_report(results, output_dir, logger)


if __name__ == "__main__":
    main()
