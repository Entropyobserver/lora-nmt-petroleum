"""Experiment 2: LoRA grid search

Research question:
    Which combination of rank, alpha and dropout gives the highest validation BLEU?

Input:
    config.yaml: experiment.gridsearch defines the grid and training size.
    Keep the training subset, validation split and training seed fixed.

Output under exp2_gridsearch/:
    raw_runs/        Metrics, adapter and training/cost.json per combination
    summaries/       results.csv, results.json and best_config.json by validation BLEU
    archive_review/  Separate tables when reading --input-dir

Run all jobs and summarize by default. Use --job_id N for one array job,
then --summarize after all jobs finish. Add --input-dir to review an archive.
"""

import os
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ROOT))  # CI can supply a temporary project.
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.experiment import (
    check_run_dirs, metrics_files, parse_job_args, prepare_experiment,
    read_config, read_json, require_complete, save_run_table, select_jobs, write_json,
)
from scripts.runtime_cost import log_cost
from scripts.evaluation.base_evaluator import check_scores


# 1. Experiment design

def build_jobs(cfg: dict) -> list[tuple[int, int, float]]:
    """Create one job per LoRA combination. The list index is the array ID."""
    # Step 1: Read the candidate values in their configured order.
    grid = cfg["experiment"]["gridsearch"]

    # Step 2: Vary dropout first, then alpha, then rank.
    return list(product(grid["r"], grid["alpha"], grid["dropout"]))


# 2. Model training and validation

def train_and_evaluate(cfg: dict, jobs: list, output_dir: Path, logger) -> None:
    """Train a fresh LoRA adapter for each combination on the same sentence pairs."""

    from scripts.model.lora_trainer import LoRATrainer, lora_settings

    # Step 1: Check all destinations before starting the first job.
    run_dirs = [output_dir / f"r{r}_a{alpha}_d{dropout}" for r, alpha, dropout in jobs]
    check_run_dirs(run_dirs)

    # Step 2: Use the project seed for both subset sampling and model training.
    seed = cfg["project"]["seed"]
    size = cfg["experiment"]["gridsearch"]["train_size"]
    train_data, val_data = DataManager(cfg, PROJECT_ROOT).search_data(size, logger)

    for (r, alpha, dropout), run_dir in zip(jobs, run_dirs, strict=True):
        logger.info("Training r=%s, alpha=%s, dropout=%s", r, alpha, dropout)
        run_dir.mkdir(parents=True, exist_ok=False)

        # Step 3: Start from the same backbone and change only the three LoRA settings.
        trainer = LoRATrainer.from_config(cfg)
        settings = lora_settings(cfg, run_dir, seed, r, alpha, dropout)

        # Step 4: Time the entire training call, including validation and adapter export.
        start = time.time()
        result = trainer.train(train_data, val_data, settings)
        seconds = time.time() - start
        log_cost(logger, result["cost"])

        # Step 5: Keep the original metrics format and release this job's model references.
        scores = {key: result[key] for key in ("bleu", "chrf", "loss")}
        check_scores(scores, loss=True)
        metrics = {
            "config": {"r": r, "alpha": alpha, "dropout": dropout},
            "val_metrics": scores,
            "training_time": seconds,
        }
        write_json(run_dir / "metrics.json", metrics)
        logger.info("val BLEU=%.4f  chrF=%.2f", scores["bleu"], scores["chrf"])
        del result, trainer


# 3. Statistical analysis

def summarize_results(folder: Path, jobs: list, input_dir: Path | None, logger) -> None:
    """Compare successful configurations and select the highest validation BLEU."""
    # Step 1: Convert each saved configuration and its validation scores into one row.
    results = []
    for path in metrics_files(input_dir or folder, "r*_a*_d*/metrics.json"):
        metrics = read_json(path)
        if metrics.get("failed"):
            continue
        config = metrics["config"]
        scores = metrics["val_metrics"]
        check_scores(scores, loss=True)
        results.append({
            "r": config["r"],
            "alpha": config["alpha"],
            "dropout": config["dropout"],
            "val_bleu": scores["bleu"],
            "val_chrf": scores["chrf"],
            "val_loss": scores["loss"],
            "model_path": str(path.parent / "training" / "final_model"),
            "training_time_seconds": metrics.get("training_time"),
        })

    # Step 2: Require exactly one successful result for every combination.
    completed = [(row["r"], row["alpha"], row["dropout"]) for row in results]
    require_complete(completed, jobs)

    # Step 3: Keep archive reviews separate from current results.
    output_dir = folder / ("archive_review" if input_dir else "summaries")
    output_dir.mkdir()
    columns = [
        "r", "alpha", "dropout", "val_bleu", "val_chrf", "val_loss",
        "model_path", "training_time_seconds", "failed",
    ]
    df = save_run_table(results, output_dir, columns=columns)

    # Step 4: Break BLEU ties by sorted metrics path, not by Slurm array ID.
    top5 = df.nlargest(5, "val_bleu", keep="first")
    logger.info("Top 5 configurations by validation BLEU:")
    for rank, row in enumerate(top5.itertuples(), 1):
        logger.info(
            "  %d. r=%s, alpha=%s, dropout=%s  val BLEU=%.4f",
            rank, row.r, row.alpha, row.dropout, row.val_bleu,
        )

    # Step 5: Save the winning configuration without rounding its score.
    best = results[top5.index[0]]
    keys = ("r", "alpha", "dropout", "val_bleu", "model_path")
    write_json(output_dir / "best_config.json", {key: best[key] for key in keys})
    logger.info(f"Results saved to {output_dir}")


# 4. Main workflow

def main() -> None:
    # Step 1: Check the fixed subset before creating any output.
    args = parse_job_args(__doc__)
    cfg = read_config(PROJECT_ROOT)
    if not args.summarize:
        size = cfg["experiment"]["gridsearch"]["train_size"]
        check_inputs(cfg, project=PROJECT_ROOT, subset_size=size)

    # Step 2: Build all rank, alpha and dropout combinations.
    jobs = build_jobs(cfg)
    selected = select_jobs(jobs, args.job_id)
    folder, logger = prepare_experiment(cfg, PROJECT_ROOT, "exp2_gridsearch", args)

    # Step 3: Train one array job or the full grid.
    if not args.summarize:
        train_and_evaluate(cfg, selected, folder / "raw_runs", logger)

    # Step 4: Rank configurations by validation BLEU after all jobs finish.
    if args.job_id is None:
        summarize_results(folder, jobs, args.input_dir, logger)


if __name__ == "__main__":
    main()
