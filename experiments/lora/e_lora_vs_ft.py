"""Experiment 6: LoRA vs full fine-tuning

Input:
    --method lora, ft or all. Both methods use the same backbone, subsets,
    seeds, training schedule and test set. Learning rate and precision differ.
    LoRA uses config.yaml's lora section, not the Experiment 4 winner.

Output under exp6_method_comparison/:
    raw_runs/{method}/  Per-size and per-seed scores and phase costs
    lora/, ft/ or all/  Reports for the requested methods
    combined/           Joint report from --summarize after separate runs
"""

import sys
import time
import argparse
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.experiment import (
    check_run_dirs, experiment_dir, get_logger, read_config, read_json,
    require_complete, run_root, save_run_table, write_json,
)
from scripts.runtime_cost import finish_cost, log_cost, start_cost
from scripts.evaluation.base_evaluator import BaseEvaluator, check_scores, translate_and_score

# Data sizes and method-specific settings

def build_data_sizes(full_size: int) -> list[int]:
    """Compare methods from 1,000 pairs up to the full training split."""
    sizes = [1000, 2000, 4000, 6000, 8000, 10000]
    return [size for size in sizes if size < full_size] + [full_size]


def build_train_config(cfg: dict, method: str, seed: int, run_dir: Path) -> dict:
    """Full fine-tuning uses its own learning rate, FP32 and no adapter."""
    from scripts.model.base_trainer import training_defaults

    settings = training_defaults(cfg, run_dir, seed)
    if method == "lora":
        settings.update(cfg["lora"])
    elif method == "ft":
        settings.update(learning_rate=cfg["training"]["ft_lr"], fp16=False, save_final_model=False)
    else:
        raise ValueError(f"Unknown method: {method}")
    return settings


def get_trainer(cfg: dict, method: str):
    from scripts.model.full_trainer import FullTrainer
    from scripts.model.lora_trainer import LoRATrainer

    trainer_class = LoRATrainer if method == "lora" else FullTrainer
    return trainer_class.from_config(cfg)


def run_dir_for(output_dir: Path, method: str, size: int, seed: int, full_size: int) -> Path:
    label = "full" if size == full_size else str(size)
    return output_dir / method / f"size{label}_seed{seed}"


# Train and evaluate one method

def run_one(method: str, size: int, seed: int, cfg: dict, train_ds, val_ds, test_ds,
            evaluator, output_dir: Path, logger) -> dict:
    """Use the same subset seed for both methods at a given size."""

    # Step 1: Create a folder for this method, training size and seed.
    run_dir = run_dir_for(output_dir, method, size, seed, len(train_ds))
    run_dir.mkdir(parents=True, exist_ok=False)

    # Step 2: The same size and seed give both methods the same sentence pairs.
    train_data = train_ds.subset(size, seed=seed).to_list()
    val_data = val_ds.to_list()

    # Step 3: Choose LoRA or full fine-tuning on the same backbone.
    trainer = get_trainer(cfg, method)
    train_config = build_train_config(cfg, method, seed, run_dir)

    # Step 4: Time the whole training call, including setup and any final export.
    # For comparisons before export, use train_validation_seconds in cost.json.
    start_time = time.time()
    train_result = trainer.train(train_data, val_data, train_config)
    train_time = time.time() - start_time
    log_cost(logger, train_result["cost"])

    # Step 5: Translate and score the same test split without COMET.
    evaluation = start_cost()
    test_metrics, _ = translate_and_score(
        trainer, train_result["model"], test_ds, train_config, evaluator
    )

    # Step 6: Record evaluation cost separately.
    evaluation_cost = finish_cost(
        evaluation,
        run_dir / "evaluation" / "cost.json",
        scope="test_generation_and_metrics",
        time_key="evaluation_wall_seconds",
        seed=seed,
        sample_count=len(test_ds),
        use_comet=False,
        test_bleu=test_metrics["bleu"],
        test_chrf=test_metrics["chrf"],
    )
    log_cost(logger, evaluation_cost)

    # Step 7: Save this run for the paired comparison.
    metrics = {
        "method": method,
        "data_size": size,
        "seed": seed,
        "val_bleu": train_result["bleu"],
        "val_chrf": train_result["chrf"],
        "val_loss": train_result["loss"],
        "test_bleu": test_metrics["bleu"],
        "test_chrf": test_metrics["chrf"],
        "training_time_seconds": train_time,
        "train_validation_seconds": train_result["cost"]["train_validation_seconds"],
        "learning_rate": train_config["learning_rate"],
        "fp16": train_config["fp16"],
        "lora": cfg["lora"] if method == "lora" else None,
    }

    write_json(run_dir / "metrics.json", metrics)

    logger.info(f" val BLEU={train_result['bleu']:.4f}  chrF={train_result['chrf']:.2f}")
    logger.info(f" test BLEU={test_metrics['bleu']:.4f}  chrF={test_metrics['chrf']:.2f}")

    return metrics


# Paired runs and reports

def run_all(methods: list, data_sizes: list, seeds: list, cfg: dict, train_ds, val_ds, test_ds,
            evaluator, output_dir: Path, logger) -> list[dict]:
    # Step 1: Check all destinations before the first training call.
    jobs = list(product(methods, data_sizes, seeds))
    check_run_dirs(run_dir_for(output_dir, *job, len(train_ds)) for job in jobs)

    # Step 2: Preserve the original method, size and seed order.
    results = []
    for index, (method, size, seed) in enumerate(jobs, 1):
        logger.info("[%d/%d] %s size=%d seed=%d", index, len(jobs), method, size, seed)
        results.append(run_one(method, size, seed, cfg, train_ds, val_ds, test_ds,
                               evaluator, output_dir, logger))
    return results


def load_paired_results(raw: Path, seeds: list[int]) -> list[dict]:
    """Validate successful pairs without opening the training or test splits."""
    # Step 1: Identify the full size from explicit full runs, never from a partial grid.
    results = []
    full_sizes = set()
    for path in sorted(raw.glob("*/size*/metrics.json")):
        row = read_json(path)
        if row.get("failed"):
            continue
        check_scores(row, "val_", loss=True)
        check_scores(row, "test_")
        size = row["data_size"]
        if type(size) is not int or size < 1:
            raise ValueError(f"Invalid training size: {path}")
        if path.parent.name.startswith("sizefull_"):
            full_sizes.add(size)
        results.append((path.parent, row))
    if len(full_sizes) != 1:
        raise ValueError("Expected one consistent full training size in completed runs")

    # Step 2: Every size and seed must have exactly one LoRA and one FT result.
    full_size = full_sizes.pop()
    sizes = build_data_sizes(full_size)
    completed = []
    for folder, row in results:
        job = (row["method"], row["data_size"], row["seed"])
        if run_dir_for(raw, *job, full_size) != folder:
            raise ValueError(f"Job mismatch: {folder}")
        completed.append(job)
    expected = product(("lora", "ft"), sizes, seeds)
    require_complete(completed, expected)
    return [row for _, row in results]


def save_report(all_results: list, output_dir: Path, logger) -> None:
    """Compare quality and training time at each data size."""
    # Step 1: Save per-seed results for the selected methods.
    df = save_run_table(all_results, output_dir, "comparison_results")

    # Step 2: Average successful runs within each method and training size.
    if not df.empty:
        groups = df.groupby(["method", "data_size"])
        summary = groups.agg(
            test_bleu_mean=("test_bleu", "mean"),
            test_bleu_std=("test_bleu", "std"),
            test_chrf_mean=("test_chrf", "mean"),
            time_mean=("training_time_seconds", "mean"),
        ).round(4)
        # Step 3: Keep the old end-to-end time. Compare methods before final export.
        if "train_validation_seconds" in df:
            times = groups["train_validation_seconds"]
            summary["train_validation_seconds_mean"] = times.mean().where(times.count() == groups.size()).round(4)
        summary.to_csv(output_dir / "summary.csv")
        logger.info(f"\n{summary}")

    logger.info(f"Results saved to {output_dir}")


# Command-line options and main workflow

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["lora", "ft", "all"], default="all")
    parser.add_argument("--summarize", action="store_true", help="Combine finished LoRA and FT jobs")
    return parser.parse_args()


def main() -> None:
    # Step 1: Read the requested methods and seeds.
    args = parse_args()
    cfg = read_config(ROOT)
    seeds = cfg["experiment"]["seeds"]
    name = "exp6_method_comparison"

    # Step 2: Validate the paired records or load the splits before creating a report.
    if args.summarize:
        results = load_paired_results(run_root(cfg) / name / "raw_runs", seeds)
    else:
        check_inputs(cfg, include_test=True)
        train_ds, val_ds, test_ds = DataManager(cfg).load_splits(include_test=True)

    # Step 3: Only training needs the dataset, trainer and evaluator.
    output_dir = experiment_dir(cfg, name, shared=True)
    report = output_dir / ("combined" if args.summarize else args.method)
    report.mkdir()
    logger = get_logger(report)
    logger.info("LoRA vs FT")
    if not args.summarize:
        data_sizes = build_data_sizes(len(train_ds))
        methods = ["lora", "ft"] if args.method == "all" else [args.method]
        logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
        results = run_all(
            methods, data_sizes, seeds, cfg, train_ds, val_ds, test_ds,
            BaseEvaluator(use_comet=False), output_dir / "raw_runs", logger,
        )

    # Step 4: Report translation quality and training time by method and size.
    save_report(results, report, logger)


if __name__ == "__main__":
    main()
