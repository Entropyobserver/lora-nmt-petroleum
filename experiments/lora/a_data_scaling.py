"""Experiment 1: Data scaling

Research question:
    How does training data size affect translation quality?

Input:
    config.yaml: experiment.train_sizes and experiment.seeds.
    Sample only the training split. Keep validation data and LoRA settings fixed.

Output under exp1_data_scaling/:
    raw_runs/        Metrics, adapter and training/cost.json per size and seed
    summaries/       Individual scores, mean and standard deviation by size,
                     and best_model.json for the best single validation run
    archive_review/  Separate tables when reading --input-dir

Run all jobs and summarize by default. Use --job_id N for one array job,
then --summarize after all jobs finish. Add --input-dir to review an archive.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", ROOT))  # CI can supply a temporary project.
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs, training_size
from scripts.experiment import (
    add_chrf_pp_summary,
    check_run_dirs, metrics_files, parse_job_args, prepare_experiment,
    read_config, read_json, require_complete, save_run_table, select_jobs, write_json,
)
from scripts.runtime_cost import log_cost
from scripts.evaluation.base_evaluator import check_scores, log_scores


# 1. Experiment design

def build_jobs(cfg: dict) -> list[tuple[int, int]]:
    """Create one job per training size and seed. The list index is the array ID."""
    # Step 1: Read the training sizes and random seeds.
    full_size = training_size(cfg, PROJECT_ROOT)
    sizes = cfg["experiment"]["train_sizes"]
    seeds = cfg["experiment"]["seeds"]

    # Step 2: Resolve "full" and reject invalid sizes before creating any output.
    sizes = [full_size if size == "full" else size for size in sizes]
    if any(type(size) is not int or not 1 <= size <= full_size for size in sizes):
        raise ValueError(f"Training sizes must be between 1 and {full_size}: {sizes}")

    # Step 3: Keep the configured seed order within each size.
    return [(size, seed) for size in sizes for seed in seeds]


# 2. Model training and validation

def train_and_evaluate(cfg: dict, jobs: list, output_dir: Path, logger) -> None:
    """Train a fresh LoRA adapter for each job and save validation scores and costs."""

    from scripts.model.base_trainer import training_defaults
    from scripts.model.lora_trainer import LoRATrainer

    # Step 1: Check all destinations before starting the first job.
    run_dirs = [output_dir / f"size_{size}" / f"seed_{seed}" for size, seed in jobs]
    check_run_dirs(run_dirs)

    # Step 2: Load the data once. Every job uses the full validation split.
    train_ds, val_ds = DataManager(cfg, PROJECT_ROOT).load_train_val()
    val_data = val_ds.to_list()

    for (size, seed), run_dir in zip(jobs, run_dirs, strict=True):
        logger.info("Training size=%s, seed=%s", size, seed)
        run_dir.mkdir(parents=True, exist_ok=False)

        # Step 3: Sample training pairs without replacement for this size and seed.
        train_data = train_ds.subset(size, seed=seed).to_list()

        # Step 4: Keep the LoRA settings fixed across jobs.
        settings = training_defaults(cfg, run_dir, seed)
        settings.update(cfg["lora"])

        # Step 5: Train and validate without opening the test split.
        trainer = LoRATrainer.from_config(cfg)
        result = trainer.train(train_data, val_data, settings)

        # Step 6: Report time, peak GPU memory and parameter counts.
        log_cost(logger, result["cost"])

        # Step 7: Save the validation scores and release this job's model references.
        metrics = {
            "data_size": size,
            "seed": seed,
            "val_bleu": result["bleu"],
            "val_chrf": result["chrf"],
            "val_chrf_pp": result["chrf_pp"],
            "val_loss": result["loss"],
            "model_path": result.get("final_model_path", ""),
        }
        write_json(run_dir / "metrics.json", metrics)
        log_scores(logger, "val", result)
        del result, trainer


# 3. Statistical analysis

def summarize_results(folder: Path, jobs: list, input_dir: Path | None, logger) -> None:
    """Compare training sizes across seeds and record the best individual run."""
    # Step 1: Collect successful runs without importing historical test scores.
    results = []
    for path in metrics_files(input_dir or folder, "size_*/seed_*/metrics.json"):
        row = read_json(path)
        if row.get("failed"):
            continue
        check_scores(row, "val_")
        results.append({key: value for key, value in row.items() if not key.startswith("test_")})

    # Step 2: Require exactly one successful result for every size and seed.
    completed = [(row["data_size"], row["seed"]) for row in results]
    require_complete(completed, jobs)

    # Step 3: Keep archive reviews separate from current results.
    output_dir = folder / ("archive_review" if input_dir else "summaries")
    output_dir.mkdir()
    columns = ["data_size", "seed", "val_bleu", "val_chrf", "val_loss", "model_path", "failed"]
    df = save_run_table(results, output_dir, columns=columns)

    # Step 4: Calculate the mean and sample standard deviation for each size.
    groups = df.groupby("data_size")
    summary = groups.agg(
        val_bleu_mean=("val_bleu", "mean"),
        val_bleu_std=("val_bleu", "std"),
        val_chrf_mean=("val_chrf", "mean"),
        val_chrf_std=("val_chrf", "std"),
    )
    if "val_chrf_pp" in df:
        add_chrf_pp_summary(summary, groups, "val_chrf_pp")
    summary.round(4).to_csv(output_dir / "summary.csv")

    # Step 5: Select the best individual model by validation BLEU.
    best = max(results, key=lambda row: row["val_bleu"])
    best_model = {
        "size": best["data_size"],
        "seed": best["seed"],
        "val_bleu": best["val_bleu"],
        "model_path": best.get("model_path", ""),
    }
    write_json(output_dir / "best_model.json", best_model)
    logger.info("Saved %d runs to %s", len(results), output_dir)


# 4. Main workflow

def main() -> None:
    # Step 1: Check the training inputs before creating any output.
    args = parse_job_args(__doc__)
    cfg = read_config(PROJECT_ROOT)
    if not args.summarize:
        check_inputs(cfg, project=PROJECT_ROOT)

    # Step 2: Build all training size and seed combinations.
    jobs = build_jobs(cfg)
    selected = select_jobs(jobs, args.job_id)
    folder, logger = prepare_experiment(cfg, PROJECT_ROOT, "exp1_data_scaling", args)

    # Step 3: Train one array job or the full set of jobs.
    if not args.summarize:
        train_and_evaluate(cfg, selected, folder / "raw_runs", logger)

    # Step 4: Summarize validation scores by training size after all jobs finish.
    if args.job_id is None:
        summarize_results(folder, jobs, args.input_dir, logger)


if __name__ == "__main__":
    main()
