"""Experiment 4: Optuna Stage 2 (candidate validation)

Input:
    Experiment 3's top_configs.json, a larger fixed training subset and
    the same validation split. Each candidate is trained with every seed.

Output under exp4_optuna_stage2/:
    config_{id}_run_{index}/  Per-run metrics, adapter and training cost
    results.csv, results.json  Individual runs
    summary.csv              Validation scores grouped by candidate
    best_config.json         Winner by mean validation BLEU for Experiment 5
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiment import (
    check_run_dirs, experiment_dir, get_logger, read_config, read_json,
    require_complete, run_root, save_run_table, write_json,
)
from experiments.lora.c_optuna_stage1 import config_key
from scripts.evaluation.base_evaluator import check_scores
from scripts.data.data_loader import DataManager, check_inputs
from scripts.model.lora_trainer import LoRATrainer, lora_settings
from scripts.runtime_cost import log_cost


# Stage 1 candidates and validation data

def load_top_configs(cfg: dict, logger) -> list[dict]:
    """Read the candidate list from the same study as this validation run."""
    top_configs = read_json(run_root(cfg) / "exp3_optuna_stage1" / "top_configs.json")
    for row in top_configs:
        check_scores(row)
    if not top_configs or len({config_key(row) for row in top_configs}) != len(top_configs):
        raise ValueError("Expected distinct, non-empty Stage 1 candidates")
    logger.info(f"Loaded {len(top_configs)} configurations from Stage 1")
    return top_configs


# Per-candidate training settings

def build_train_config(cfg: dict, config: dict, seed: int, run_dir: Path) -> dict:
    """Apply only the candidate's LoRA parameters and the Stage 2 schedule."""
    stage = cfg["experiment"]["stage2"]
    settings = lora_settings(cfg, run_dir, seed, config["r"], config["alpha"], config["dropout"])
    settings.update(
        epochs=stage.get("epochs", settings["epochs"]),
        early_stopping_patience=stage.get("early_stopping_patience", settings["early_stopping_patience"]),
    )
    return settings


# Per-seed training and recovery

def result_row(metrics: dict, config_idx: int, run_dir: Path) -> dict:
    """Use the same report columns for new and recovered runs."""
    config = metrics["config"]
    scores = metrics["val_metrics"]
    return {
        "config_id": config_idx,
        "run": metrics["run"],
        "seed": metrics["seed"],
        "r": config["r"],
        "alpha": config["alpha"],
        "dropout": config["dropout"],
        "stage1_bleu": config["bleu"],
        "val_bleu": scores["bleu"],
        "val_chrf": scores["chrf"],
        "val_loss": scores["loss"],
        "model_path": str(run_dir / "training" / "final_model"),
        "training_time": metrics["training_time"],
    }


def check_export(folder: Path, saved: dict) -> None:
    """Verify the saved scores, training cost and adapter before reusing a seed."""
    scores = saved["val_metrics"]
    check_scores(scores, loss=True)
    if not math.isfinite(saved["training_time"]) or saved["training_time"] < 0:
        raise ValueError(f"Invalid training time: {folder}")

    training = folder / "training"
    cost = read_json(training / "cost.json")
    if (config_key(cost) != config_key(saved["config"])
            or cost["val_bleu"] != scores["bleu"] or cost["val_chrf"] != scores["chrf"]):
        raise ValueError(f"Training cost and metrics disagree: {folder}")

    model = training / "final_model"
    weights = [model / "adapter_model.safetensors", model / "adapter_model.bin"]
    completed = cost["status"] == "completed" and cost["seed"] == saved["seed"] and cost["final_export"]
    if not completed or not (model / "adapter_config.json").is_file() or not any(
        path.is_file() and path.stat().st_size for path in weights
    ):
        raise ValueError(f"Incomplete Stage 2 export: {folder}")


def resume_seed(folder: Path, config: dict, run: int, seed: int) -> tuple[Path, dict | None]:
    """Reuse a verified run or leave interrupted attempts intact and try a fresh folder."""
    attempt = folder
    retry = 0
    while attempt.exists():
        path = attempt / "metrics.json"
        if path.is_file():
            saved = read_json(path)
            if saved["config"] != config or saved["run"] != run or saved["seed"] != seed:
                raise ValueError(f"Candidate or seed changed: {path}")
            if not saved.get("failed"):
                check_export(attempt, saved)
                return attempt, saved
        retry += 1
        attempt = folder.with_name(f"{folder.name}_retry_{retry}")
    return attempt, None


def run_one(config: dict, config_idx: int, run: int, cfg: dict, train_data: list,
            val_data: list, output_dir: Path, logger, *, resume: bool = False) -> dict:
    """The run index identifies a folder; the configured seed controls training."""
    # Step 1: Match the run index to its training seed and output folder.
    seed = cfg["experiment"]["seeds"][run]
    run_dir = output_dir / f"config_{config_idx}_run_{run}"
    if resume:
        run_dir, saved = resume_seed(run_dir, config, run, seed)
        if saved is not None:
            logger.info("Reusing completed seed %d: %s", seed, run_dir)
            return result_row(saved, config_idx, run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)

    # Step 2: Start from the original NLLB weights for each run.
    trainer = LoRATrainer.from_config(cfg)

    # Step 3: Use the shortlisted LoRA settings with the Stage 2 schedule.
    train_config = build_train_config(cfg, config, seed, run_dir)

    # Step 4: Train on the shared subset and score the full validation split.
    config_start = time.time()
    train_result = trainer.train(train_data, val_data, train_config)
    config_time = time.time() - config_start
    log_cost(logger, train_result["cost"])

    # Step 5: Save the nested metrics file and return a flat row for the summary.
    val_metrics = {key: train_result[key] for key in ("bleu", "chrf", "loss")}
    run_metrics = {
        "config": config,
        "run": run,
        "seed": seed,
        "val_metrics": val_metrics,
        "training_time": config_time,
    }
    write_json(run_dir / "metrics.json", run_metrics)

    logger.info("val BLEU=%.4f  chrF=%.2f", val_metrics["bleu"], val_metrics["chrf"])
    return result_row(run_metrics, config_idx, run_dir)


def run_all(top_configs: list, cfg: dict, train_data: list, val_data: list, output_dir: Path, logger,
            *, resume: bool = False) -> list:
    num_runs = len(cfg["experiment"]["seeds"])
    results = []

    logger.info("Configs=%d | Runs per config=%d", len(top_configs), num_runs)
    for config_idx, config in enumerate(top_configs):
        logger.info("Config %d: %s", config_idx + 1, config)
        for run in range(num_runs):
            logger.info("Run %d/%d", run + 1, num_runs)
            results.append(run_one(config, config_idx, run, cfg, train_data, val_data,
                                   output_dir, logger, resume=resume))
    return results


# Candidate ranking

def save_report(results: list, output_dir: Path, logger, expected_seeds: list[int], num_configs: int) -> None:
    """Choose a configuration by mean BLEU, not by its best individual seed."""
    # Step 1: Check scores and keep all runs in the detailed report.
    for row in results:
        if not row.get("failed"):
            check_scores(row, "val_", loss=True)
    df = save_run_table(results, output_dir)
    if df.empty:
        raise RuntimeError("No successful Stage 2 runs")

    # Step 2: Keep full precision when comparing averages across seeds.
    summary = df.groupby("config_id").agg(
        val_bleu_mean=("val_bleu", "mean"),
        val_bleu_std=("val_bleu", "std"),
        val_chrf_mean=("val_chrf", "mean"),
        val_loss_mean=("val_loss", "mean"),
        runs=("seed", "count"),
    )
    summary.to_csv(output_dir / "summary.csv")
    logger.info(f"\n{summary}")

    # Step 3: Keep partial reports but never select an incomplete winner.
    completed = list(zip(df["config_id"], df["seed"]))
    expected = [(i, seed) for i in range(num_configs) for seed in expected_seeds]
    require_complete(completed, expected)
    best_id = summary["val_bleu_mean"].idxmax()
    scores = summary.loc[best_id]

    # Step 4: Save the winning averages and one representative model path.
    candidates = df.loc[df["config_id"] == best_id]
    best = candidates.loc[candidates["val_bleu"].idxmax()]
    best_config = {
        "config_id": int(best_id),
        "r": int(best["r"]),
        "alpha": int(best["alpha"]),
        "dropout": float(best["dropout"]),
        "val_bleu_mean": float(scores["val_bleu_mean"]),
        "val_bleu_std": float(scores["val_bleu_std"]) if len(expected_seeds) > 1 else None,
        "model_path": str(best["model_path"]),
    }
    with (output_dir / "best_config.json").open("x", encoding="utf-8") as file:
        json.dump(best_config, file, indent=2, allow_nan=False)

    logger.info("All training calls including setup and export: %.2f h", df["training_time"].sum() / 3600)
    logger.info(
        "BEST CONFIG BY VALIDATION BLEU: r=%s alpha=%s dropout=%s mean BLEU=%.4f",
        best["r"], best["alpha"], best["dropout"], scores["val_bleu_mean"],
    )


# Main workflow

def main() -> None:
    # Step 1: Check the Stage 1 candidates before creating a new run.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resume", action="store_true", help="Reuse verified Stage 2 seeds after interruption")
    args = parser.parse_args()
    cfg = read_config(ROOT)
    size = cfg["experiment"]["stage2"]["train_size"]
    check_inputs(cfg, subset_size=size)
    top_configs = load_top_configs(cfg, logging.getLogger(__name__))
    folder = run_root(cfg) / "exp4_optuna_stage2"
    if args.resume and folder.exists():
        if not (folder.parent / "config.json").is_file():
            raise FileNotFoundError("Cannot verify the original Stage 2 configuration")
        reports = ("best_config.json", "results.csv", "results.json", "summary.csv")
        check_run_dirs(folder / name for name in reports)
    output_dir = experiment_dir(cfg, folder.name, shared=args.resume)
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 4: STAGE 2 VALIDATION")

    # Step 2: Prepare one fixed training subset and the full validation split.
    train_data, val_data = DataManager(cfg).search_data(size, logger)

    # Step 3: Validate each candidate with every training seed.
    results = run_all(top_configs, cfg, train_data, val_data, output_dir, logger, resume=args.resume)

    # Step 4: Select the winner by mean validation BLEU for Experiment 5.
    seeds = cfg["experiment"]["seeds"]
    save_report(results, output_dir, logger, seeds, len(top_configs))


if __name__ == "__main__":
    main()
