"""Experiment 2: LoRA grid search

Input:
    config.yaml: experiment.gridsearch defines the parameter combinations.
    Use the same training subset and validation data for every combination.

Output under exp2_gridsearch/:
    raw_runs/     Metrics, adapter and training/cost.json per combination
    summaries/    Results in CSV and JSON, best_config.json by validation BLEU
    archive_review/  Separate tables when reading --input-dir

Run all jobs and summarize by default. Use --job_id for one job or
--summarize to read completed jobs without loading the training libraries.
"""

import os
import sys
import time
from itertools import product
from pathlib import Path

# 1. Paths and configuration
# CI can read a temporary config while importing code from this checkout.
ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ROOT))
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.experiment import (
    check_run_dirs, metrics_files, parse_job_args, prepare_experiment,
    read_config, read_json, require_complete, save_run_table, select_jobs, write_json,
)
from scripts.runtime_cost import log_cost
from scripts.evaluation.base_evaluator import check_scores


# 2. Job order

def build_param_grid(cfg: dict) -> list[tuple[int, int, float]]:
    """Map each array ID to one rank, alpha and dropout combination."""
    grid = cfg["experiment"]["gridsearch"]
    return list(product(grid["r"], grid["alpha"], grid["dropout"]))


# 3. Training

def build_train_config(cfg: dict, r: int, alpha: int, dropout: float, config_output_dir: Path) -> dict:
    """Vary the adapter settings but keep the training seed fixed."""
    from scripts.model.lora_trainer import lora_settings

    return lora_settings(cfg, config_output_dir, cfg["project"]["seed"], r, alpha, dropout)


def run_dir_for(output_dir: Path, r: int, alpha: int, dropout: float) -> Path:
    return output_dir / f"r{r}_a{alpha}_d{dropout}"


def run_one_config(r: int, alpha: int, dropout: float, cfg: dict, train_data: list,
                   val_data: list, output_dir: Path, logger) -> dict:
    """Train one adapter on the fixed grid-search subset."""

    from scripts.model.lora_trainer import LoRATrainer

    # Step 1: Give each grid combination its own output folder.
    config_output_dir = run_dir_for(output_dir, r, alpha, dropout)
    config_output_dir.mkdir(parents=True, exist_ok=False)

    # Step 2: Start from the original NLLB weights for each run.
    trainer = LoRATrainer.from_config(cfg)

    # Step 3: Change only rank, alpha and dropout.
    train_config = build_train_config(cfg, r, alpha, dropout, config_output_dir)

    # Step 4: Train on the shared subset and score the full validation split.
    config_start = time.time()
    train_result = trainer.train(train_data, val_data, train_config)
    config_time = time.time() - config_start
    log_cost(logger, train_result["cost"])

    # Step 5: Save the nested metrics file and return a flat row for the summary.
    scores = {key: train_result[key] for key in ("bleu", "chrf", "loss")}
    metrics = {
        "config": {"r": r, "alpha": alpha, "dropout": dropout},
        "val_metrics": scores,
        "training_time": config_time,
    }
    write_json(config_output_dir / "metrics.json", metrics)

    logger.info("val BLEU=%.4f  chrF=%.2f", scores["bleu"], scores["chrf"])
    return result_row(metrics, train_result.get("final_model_path", ""))


def train_jobs(cfg: dict, selected: list, raw: Path, logger) -> None:
    """Load the train and validation splits once for the selected jobs."""
    # Step 1: Check all selected outputs before starting the first job.
    check_run_dirs(run_dir_for(raw, *params) for params in selected)

    # Step 2: Reuse the same training subset and full validation split.
    size = cfg["experiment"]["gridsearch"]["train_size"]
    train_data, val_data = DataManager(cfg, PROJECT_ROOT).search_data(size, logger)

    # Step 3: Run one combination per array worker, or the whole grid locally.
    for r, alpha, dropout in selected:
        logger.info("Training r=%s, alpha=%s, dropout=%s", r, alpha, dropout)
        run_one_config(r, alpha, dropout, cfg, train_data, val_data, raw, logger)


# 4. Validation results and summary

def result_row(metrics: dict, model_path: str) -> dict:
    """Use the same columns for newly trained and archived configurations."""
    config = metrics["config"]
    scores = metrics["val_metrics"]
    check_scores(scores, loss=True)
    return {
        "r": config["r"],
        "alpha": config["alpha"],
        "dropout": config["dropout"],
        "val_bleu": scores["bleu"],
        "val_chrf": scores["chrf"],
        "val_loss": scores["loss"],
        "model_path": model_path,
        "training_time_seconds": metrics.get("training_time", 0),
    }


def collect_results(output_dir: Path) -> list[dict]:
    results = []
    for path in metrics_files(output_dir, "r*_a*_d*/metrics.json"):
        metrics = read_json(path)
        if not metrics.get("failed"):
            model = path.parent / "training" / "final_model"
            results.append(result_row(metrics, str(model)))
    return results


def summarize_results(folder: Path, jobs: list, input_dir: Path | None, logger) -> None:
    """Keep the original run order in the files and rank only for selection."""
    # Step 1: Check that every parameter combination finished exactly once.
    results = collect_results(input_dir or folder)
    require_complete([(row["r"], row["alpha"], row["dropout"]) for row in results], jobs)

    # Step 2: Save all configurations with the original CSV columns.
    output_dir = folder / ("archive_review" if input_dir else "summaries")
    output_dir.mkdir()
    columns = [
        "r", "alpha", "dropout", "val_bleu", "val_chrf", "val_loss",
        "model_path", "training_time_seconds", "failed",
    ]
    df = save_run_table(results, output_dir, columns=columns)

    # Step 3: Rank by validation BLEU, keeping the first run in a tie.
    top5 = df.nlargest(5, "val_bleu", keep="first")
    logger.info("Top 5 configurations by validation BLEU:")
    for rank, row in enumerate(top5.itertuples(), 1):
        logger.info(
            "  %d. r=%s, alpha=%s, dropout=%s  val BLEU=%.4f",
            rank, row.r, row.alpha, row.dropout, row.val_bleu,
        )

    # Step 4: Save the winning configuration without rounding its score.
    best = results[top5.index[0]]
    keys = ("r", "alpha", "dropout", "val_bleu", "model_path")
    write_json(output_dir / "best_config.json", {key: best[key] for key in keys})
    logger.info(f"Results saved to {output_dir}")


# 5. Main workflow

def main() -> None:
    # Step 1: Check the fixed subset before creating any output.
    args = parse_job_args(__doc__)
    cfg = read_config(PROJECT_ROOT)
    if not args.summarize:
        size = cfg["experiment"]["gridsearch"]["train_size"]
        check_inputs(cfg, project=PROJECT_ROOT, subset_size=size)

    # Step 2: Build all rank, alpha and dropout combinations.
    jobs = build_param_grid(cfg)
    selected = select_jobs(jobs, args.job_id)
    folder, logger = prepare_experiment(cfg, PROJECT_ROOT, "exp2_gridsearch", args)

    # Step 3: Train one array job or the full grid.
    if not args.summarize:
        train_jobs(cfg, selected, folder / "raw_runs", logger)

    # Step 4: Rank configurations by validation BLEU after all jobs finish.
    if args.job_id is None:
        summarize_results(folder, jobs, args.input_dir, logger)


if __name__ == "__main__":
    main()
