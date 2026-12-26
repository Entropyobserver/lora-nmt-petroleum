"""Experiment 1: Data scaling

Input:
    config.yaml: experiment.train_sizes and experiment.seeds.
    Sample only the training split. Keep validation data and LoRA settings fixed.

Output under exp1_data_scaling/:
    raw_runs/     Metrics, adapter and training/cost.json per size and seed
    summaries/    Individual scores, mean and standard deviation by size,
                  and best_model.json for the best single validation run
    archive_review/  Separate tables when reading --input-dir

Run all jobs and summarize by default. Use --job_id for one job or
--summarize to read completed jobs without loading the training libraries.
"""

import os
import sys
from pathlib import Path

# 1. Paths and configuration
# CI can read a temporary config while importing code from this checkout.
ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ROOT))
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs, training_size
from scripts.experiment import (
    check_run_dirs, metrics_files, parse_job_args, prepare_experiment,
    read_config, read_json, require_complete, save_run_table, select_jobs, write_json,
)
from scripts.runtime_cost import log_cost
from scripts.evaluation.base_evaluator import check_scores


# 2. Job order

def build_all_jobs(cfg: dict) -> list[tuple[int, int]]:
    """Resolve full to the actual training size. The list index is the array ID."""
    train_size = training_size(cfg, PROJECT_ROOT)

    experiment = cfg["experiment"]
    sizes = [train_size if size == "full" else size for size in experiment["train_sizes"]]
    if any(type(size) is not int or not 1 <= size <= train_size for size in sizes):
        raise ValueError(f"Training sizes must be between 1 and {train_size}: {sizes}")
    seeds = experiment["seeds"]
    return [(size, seed) for size in sizes for seed in seeds]


# 3. Training

def run_dir_for(output_dir: Path, size: int, seed: int) -> Path:
    return output_dir / f"size_{size}" / f"seed_{seed}"


def run_one(size: int, seed: int, cfg: dict, train_ds, val_ds, output_dir: Path, logger) -> dict:
    """Train one LoRA adapter for a single training size and random seed."""

    from scripts.model.base_trainer import training_defaults
    from scripts.model.lora_trainer import LoRATrainer

    # Step 1: Create a separate folder for this run, e.g. size_1000/seed_42.
    run_dir = run_dir_for(output_dir, size, seed)
    run_dir.mkdir(parents=True, exist_ok=False)

    # Step 2: Sample without replacement from the full training set.
    # Keep the entire validation set the same for every run.
    train_data = train_ds.subset(size, seed=seed).to_list()
    val_data = val_ds.to_list()

    # Step 3: Initialize the English-to-Norwegian trainer.
    trainer = LoRATrainer.from_config(cfg)

    # Step 4: Keep the training and LoRA settings fixed across data sizes.
    train_config = training_defaults(cfg, run_dir, seed)
    train_config.update(cfg["lora"])

    # Step 5: Train and validate. The test set is not used in Experiment 1.
    train_result = trainer.train(train_data, val_data, train_config)

    # Step 6: Report time, GPU memory and trainable parameters from training/cost.json.
    log_cost(logger, train_result["cost"])

    # Step 7: Save the validation scores for the summary.
    metrics = {
        "data_size": size,
        "seed": seed,
        "val_bleu": train_result["bleu"],
        "val_chrf": train_result["chrf"],
        "val_loss": train_result["loss"],
        "model_path": train_result.get("final_model_path", ""),
    }

    write_json(run_dir / "metrics.json", metrics)

    logger.info("val BLEU=%.4f  chrF=%.2f", metrics["val_bleu"], metrics["val_chrf"])
    return metrics


def train_jobs(cfg: dict, selected: list, raw: Path, logger) -> None:
    """Load the train and validation splits once for the selected jobs."""
    check_run_dirs(run_dir_for(raw, size, seed) for size, seed in selected)
    train, val = DataManager(cfg, PROJECT_ROOT).load_train_val()

    for size, seed in selected:
        logger.info("Training size=%s, seed=%s", size, seed)
        run_one(size, seed, cfg, train, val, raw, logger)


# 4. Validation results and summary

def collect_results(output_dir: Path) -> list[dict]:
    """Read completed runs without importing historical test scores."""
    results = []
    for path in metrics_files(output_dir, "size_*/seed_*/metrics.json"):
        row = read_json(path)
        if row.get("failed"):
            continue
        check_scores(row, "val_")
        results.append({key: value for key, value in row.items() if not key.startswith("test_")})
    return results


def summarize_results(folder: Path, jobs: list, input_dir: Path | None, logger) -> None:
    """Compare training sizes across seeds and record the best individual run."""
    # Step 1: Check all size and seed pairs before writing any report.
    results = collect_results(input_dir or folder)
    require_complete([(row["data_size"], row["seed"]) for row in results], jobs)

    # Step 2: Save the original per-seed columns.
    output_dir = folder / ("archive_review" if input_dir else "summaries")
    output_dir.mkdir()
    columns = ["data_size", "seed", "val_bleu", "val_chrf", "val_loss", "model_path", "failed"]
    df = save_run_table(results, output_dir, columns=columns)

    # Step 3: Calculate the mean and sample standard deviation for each size.
    summary = df.groupby("data_size").agg(
        val_bleu_mean=("val_bleu", "mean"),
        val_bleu_std=("val_bleu", "std"),
        val_chrf_mean=("val_chrf", "mean"),
        val_chrf_std=("val_chrf", "std"),
    ).round(4)
    summary.to_csv(output_dir / "summary.csv")

    # Step 4: Select the best individual model by validation BLEU.
    best = max(results, key=lambda row: row["val_bleu"])
    best_model = {
        "size": best["data_size"],
        "seed": best["seed"],
        "val_bleu": best["val_bleu"],
        "model_path": best.get("model_path", ""),
    }
    write_json(output_dir / "best_model.json", best_model)
    logger.info("Saved %d runs to %s", len(results), output_dir)


# 5. Main workflow

def main() -> None:
    # Step 1: Check the training inputs before creating any output.
    args = parse_job_args(__doc__)
    cfg = read_config(PROJECT_ROOT)
    if not args.summarize:
        check_inputs(cfg, project=PROJECT_ROOT)

    # Step 2: Build all training size and seed combinations.
    jobs = build_all_jobs(cfg)
    selected = select_jobs(jobs, args.job_id)
    folder, logger = prepare_experiment(cfg, PROJECT_ROOT, "exp1_data_scaling", args)

    # Step 3: Train one array job or the full set of jobs.
    if not args.summarize:
        train_jobs(cfg, selected, folder / "raw_runs", logger)

    # Step 4: Summarize validation scores by training size after all jobs finish.
    if args.job_id is None:
        summarize_results(folder, jobs, args.input_dir, logger)


if __name__ == "__main__":
    main()
