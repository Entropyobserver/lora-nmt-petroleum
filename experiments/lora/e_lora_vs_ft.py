"""Experiment 6: LoRA vs full fine-tuning

Research question:
    How do translation quality and training time compare at each data size?

Input:
    --method lora, ft or all. Both methods use the same subsets, seeds and test set.
    LoRA uses config.yaml's lora section, not the Experiment 4 winner.
    Use --resume after interruption or --summarize to combine separate runs.

Output under exp6_method_comparison/:
    raw_runs/{method}/  Per-run metrics, training and evaluation costs
    lora/, ft/ or all/  Individual scores and means by training size
    combined/           Paired report from --summarize
"""

import argparse
import math
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import BaseEvaluator, check_scores, log_scores, translate_and_score
from scripts.experiment import (
    add_chrf_pp_summary,
    check_run_dirs, get_logger, job_attempt, prepare_report, read_config, read_json,
    require_complete, resume_job, run_root, save_run_table, write_json,
)
from scripts.runtime_cost import finish_cost, log_cost, start_cost

EXPERIMENT = "exp6_method_comparison"
REPORTS = ("comparison_results.csv", "comparison_results.json", "summary.csv")


# 1. Command-line options and paired jobs

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["lora", "ft", "all"], default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize", action="store_true", help="Combine finished LoRA and FT jobs")
    mode.add_argument("--resume", action="store_true", help="Reuse verified runs after interruption")
    return parser.parse_args()


def build_jobs(full_size, seeds, method="all"):
    """Match both methods by training size and seed. Include the full split once."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct, non-empty training seeds")
    methods = ["lora", "ft"] if method == "all" else [method]
    sizes = [size for size in (1000, 2000, 4000, 6000, 8000, 10000) if size < full_size]
    sizes.append(full_size)

    jobs = {}
    for name, size, seed in product(methods, sizes, seeds):
        label = "full" if size == full_size else str(size)
        jobs[name, size, seed] = Path(name) / f"size{label}_seed{seed}"
    return jobs


# 2. Training time and resume checks

def check_training_times(row, source):
    """Older reports may omit pre-export time, but recorded times must be valid."""
    for key in ("training_time_seconds", "train_validation_seconds"):
        if key == "train_validation_seconds" and key not in row:
            continue
        seconds = row.get(key)
        if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
            raise ValueError(f"Missing or invalid training time: {key} in {source}")


def check_saved_result(folder, saved, expected):
    """Check method settings and timing in addition to the shared cost checks."""
    for key, value in expected.items():
        if saved[key] != value:
            raise ValueError(f"Comparison settings changed: {key} in {folder}")
    check_training_times(saved, folder)
    if "train_validation_seconds" not in saved:
        raise ValueError(f"Missing pre-export training time: {folder}")


# 3. Train and evaluate one method, size and seed

def train_and_evaluate(cfg, job, data, evaluator, folder, logger, *, resume=False):
    """Train one model and score its test translations with BLEU and chrF."""
    from scripts.model.base_trainer import comparison_settings
    from scripts.model.full_trainer import FullTrainer
    from scripts.model.lora_trainer import LoRATrainer

    # Step 1: Use the method's learning rate, precision and adapter settings.
    method, size, seed = job
    train, val_data, test = data
    settings = comparison_settings(cfg, method, seed, folder)
    run = {"method": method, "data_size": size, "seed": seed}
    params = {
        "learning_rate": settings["learning_rate"],
        "fp16": settings["fp16"],
        "lora": cfg["lora"] if method == "lora" else None,
    }
    if resume:
        folder, saved = resume_job(folder, "metrics.json", settings, (size, len(val_data), len(test)))
        if saved is not None:
            check_saved_result(folder, saved, {**run, **params})
            logger.info("Reusing completed run: %s", folder)
            return saved
        settings["output_dir"] = str(folder / "training")

    # Step 2: The same size and seed select the same sentence pairs for both methods.
    folder.mkdir(parents=True, exist_ok=False)
    subset = train.subset(size, seed=seed).to_list()
    trainer = LoRATrainer.from_config(cfg) if method == "lora" else FullTrainer.from_config(cfg)

    # Step 3: Keep the full call time separate from training and validation before export.
    start = time.time()
    result = trainer.train(subset, val_data, settings)
    seconds = time.time() - start
    log_cost(logger, result["cost"])

    # Step 4: Time test generation and scoring only, without COMET or file writes.
    timer = start_cost()
    scores, _ = translate_and_score(trainer, result["model"], test, settings, evaluator)
    test_scores = {f"test_{key}": scores[key] for key in ("bleu", "chrf", "chrf_pp")}
    cost = finish_cost(
        timer, folder / "evaluation" / "cost.json",
        scope="test_generation_and_metrics", time_key="evaluation_wall_seconds",
        seed=seed, sample_count=len(test), use_comet=False, **test_scores,
    )
    log_cost(logger, cost)

    # Step 5: Save one row for the paired comparison.
    metrics = {
        **run,
        "val_bleu": result["bleu"],
        "val_chrf": result["chrf"],
        "val_chrf_pp": result["chrf_pp"],
        "val_loss": result["loss"],
        **test_scores,
        "training_time_seconds": seconds,
        "train_validation_seconds": result["cost"]["train_validation_seconds"],
        **params,
    }
    write_json(folder / "metrics.json", metrics)
    log_scores(logger, "val", result)
    log_scores(logger, "test", scores)
    return metrics


# 4. Paired results and statistics

def load_paired_results(raw_dir, seeds):
    """Combine separate jobs without loading the models or any data split."""
    # Step 1: Read successful attempts in folder order and check their scores.
    results = []
    completed = []
    full_sizes = set()
    for path in sorted(raw_dir.glob("*/size*/metrics.json")):
        row = read_json(path)
        if row.get("failed"):
            continue
        check_scores(row, "val_", loss=True)
        check_scores(row, "test_")
        check_training_times(row, path)
        size = row["data_size"]
        if type(size) is not int or size < 1:
            raise ValueError(f"Invalid training size: {path}")

        original, _ = job_attempt(path.parent)
        if original.name.startswith("sizefull_"):
            full_sizes.add(size)
        job = (row["method"], size, row["seed"])
        completed.append((job, original.relative_to(raw_dir)))
        results.append(row)

    # Step 2: Never mistake the largest completed subset for the full split.
    if len(full_sizes) != 1:
        raise ValueError("Expected one consistent full training size in completed runs")
    expected = build_jobs(full_sizes.pop(), seeds)
    require_complete(completed, expected.items())
    return results


def summarize_results(results, output_dir, logger):
    """Compare quality and training time within each method and data size."""
    # Step 1: Check in-memory runs too, before writing any report files.
    for index, row in enumerate(results, 1):
        if not row.get("failed"):
            check_training_times(row, f"result {index}")
    df = save_run_table(results, output_dir, "comparison_results")
    if df.empty:
        logger.info("Results saved to %s", output_dir)
        return

    # Step 2: Average only successful runs within each method and size.
    groups = df.groupby(["method", "data_size"])
    summary = groups.agg(
        test_bleu_mean=("test_bleu", "mean"),
        test_bleu_std=("test_bleu", "std"),
        test_chrf_mean=("test_chrf", "mean"),
        time_mean=("training_time_seconds", "mean"),
    )
    if "test_chrf_pp" in df:
        add_chrf_pp_summary(summary, groups, "test_chrf_pp")
    summary = summary.round(4)

    # Older runs may lack pre-export timing. Never average only part of a group.
    if "train_validation_seconds" in df:
        times = groups["train_validation_seconds"]
        complete = times.count() == groups.size()
        summary["train_validation_seconds_mean"] = times.mean().where(complete).round(4)
    summary.to_csv(output_dir / "summary.csv")
    logger.info("\n%s", summary.to_string())
    logger.info("Results saved to %s", output_dir)


# 5. Main workflow

def main():
    # Step 1: Choose the method and output batch.
    args = parse_args()
    cfg = read_config(ROOT)
    seeds = cfg["experiment"]["seeds"]
    raw_dir = run_root(cfg) / EXPERIMENT / "raw_runs"

    # Step 2: Combine finished jobs without loading any data or models.
    if args.summarize:
        results = load_paired_results(raw_dir, seeds)
        report = prepare_report(cfg, EXPERIMENT, REPORTS, resume=False, method="combined")
        return summarize_results(results, report, get_logger(report))

    # Step 3: Load the splits once and protect every run before training.
    check_inputs(cfg, include_test=True)
    train, val, test = DataManager(cfg).load_splits(include_test=True)
    jobs = build_jobs(len(train), seeds, args.method)
    report = prepare_report(cfg, EXPERIMENT, REPORTS, resume=args.resume, method=args.method)
    if not args.resume:
        check_run_dirs(raw_dir / folder for folder in jobs.values())
    logger = get_logger(report)
    logger.info("Train: %d | Val: %d | Test: %d", len(train), len(val), len(test))
    data = (train, val.to_list(), test)
    evaluator = BaseEvaluator(use_comet=False)

    # Step 4: Train each method in the same size and seed order.
    results = []
    for index, (job, folder) in enumerate(jobs.items(), 1):
        logger.info("[%d/%d] %s size=%d seed=%d", index, len(jobs), *job)
        result = train_and_evaluate(
            cfg, job, data, evaluator, raw_dir / folder, logger, resume=args.resume
        )
        results.append(result)

    # Step 5: Report translation quality and training time by size.
    summarize_results(results, report, logger)


if __name__ == "__main__":
    main()
