"""Experiment 4: Optuna Stage 2 (candidate validation)

Research question:
    Which shortlisted configuration has the highest mean validation BLEU across seeds?

Input:
    Experiment 3's top_configs.json, a larger fixed training subset and
    the same validation split. Each candidate is trained with every seed.

Output under exp4_optuna_stage2/:
    config_{id}_run_{index}/  Per-run metrics, adapter and training cost
    results.csv, results.json  Individual runs
    summary.csv              Validation scores grouped by candidate
    best_config.json         Winner by mean validation BLEU for Experiment 5

Use --resume only after an interrupted job stops. Incomplete runs restart in new folders.
"""

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiment import (
    add_chrf_pp_summary,
    get_logger, job_attempt, lora_key, prepare_report, read_config, read_json,
    require_complete, run_root, save_run_table, write_json,
)
from scripts.evaluation.base_evaluator import check_scores, log_scores
from scripts.data.data_loader import DataManager, check_inputs
from scripts.runtime_cost import log_cost


# 1. Experiment design

def build_jobs(cfg: dict) -> list:
    """Pair every distinct Stage 1 candidate with each training seed."""
    # Step 1: Verify the shortlist from this run, preserving its order.
    candidates = read_json(run_root(cfg) / "exp3_optuna_stage1" / "top_configs.json")
    for config in candidates:
        check_scores(config)
    if not candidates or len({lora_key(row) for row in candidates}) != len(candidates):
        raise ValueError("Expected distinct, non-empty Stage 1 candidates")

    # Step 2: The run index names the folder; the seed controls model training.
    seeds = cfg["experiment"]["seeds"]
    return [(config_id, config, run, seed)
            for config_id, config in enumerate(candidates)
            for run, seed in enumerate(seeds)]


# 2. Checks for --resume only

def check_saved_result(folder: Path, config: dict, run: int, seed: int) -> dict | None:
    """Return a verified seed result, or None if this attempt did not finish."""
    # Step 1: Never reuse scores from another candidate or seed.
    path = folder / "metrics.json"
    if not path.is_file():
        return None
    saved = read_json(path)
    if saved["config"] != config or saved["run"] != run or saved["seed"] != seed:
        raise ValueError(f"Candidate or seed changed: {path}")
    if saved.get("failed"):
        return None

    # Step 2: Match the validation scores and LoRA settings to the training record.
    scores = saved["val_metrics"]
    check_scores(scores, loss=True)
    seconds = saved["training_time"]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid training time: {folder}")
    cost = read_json(folder / "training/cost.json")
    if (lora_key(cost) != lora_key(config) or cost["val_bleu"] != scores["bleu"]
            or cost["val_chrf"] != scores["chrf"]
            or cost.get("val_chrf_pp") != scores.get("chrf_pp")):
        raise ValueError(f"Training cost and metrics disagree: {folder}")

    # Step 3: Require a complete adapter export in either supported format.
    model = folder / "training/final_model"
    weights = [model / "adapter_model.safetensors", model / "adapter_model.bin"]
    has_weights = any(path.is_file() and path.stat().st_size > 0 for path in weights)
    complete = cost["status"] == "completed" and cost["seed"] == seed and cost["final_export"]
    if not complete or not (model / "adapter_config.json").is_file() or not has_weights:
        raise ValueError(f"Incomplete Stage 2 export: {folder}")
    return saved


# 3. Model training and validation

def train_and_evaluate(cfg: dict, jobs: list, output_dir: Path, logger, *, resume=False) -> list[dict]:
    """Validate all candidates on one fixed subset, reusing only verified seed runs."""
    from scripts.model.lora_trainer import LoRATrainer, lora_settings

    # Step 1: Changing the training seed must not change the sampled sentence pairs.
    stage = cfg["experiment"]["stage2"]
    train_data, val_data = DataManager(cfg).search_data(stage["train_size"], logger)
    results = []

    for config_id, config, run, seed in jobs:
        logger.info("Config %d | seed=%d", config_id + 1, seed)
        run_dir = output_dir / f"config_{config_id}_run_{run}"
        metrics = None

        # Step 2: Skip interrupted attempts without overwriting their files.
        while resume and run_dir.exists():
            metrics = check_saved_result(run_dir, config, run, seed)
            if metrics is not None:
                break
            _, run_dir = job_attempt(run_dir)

        if metrics is not None:
            logger.info("Reusing completed seed %d: %s", seed, run_dir)
        else:
            # Step 3: Start from NLLB, not the Stage 1 adapter.
            run_dir.mkdir(parents=True, exist_ok=False)
            trainer = LoRATrainer.from_config(cfg)
            settings = lora_settings(cfg, run_dir, seed, config["r"], config["alpha"], config["dropout"])
            for key in ("epochs", "early_stopping_patience"):
                if key in stage:
                    settings[key] = stage[key]

            # Step 4: Keep the full training-call time separate from cost.json.
            start = time.time()
            result = trainer.train(train_data, val_data, settings)
            seconds = time.time() - start
            log_cost(logger, result["cost"])
            scores = {key: result[key] for key in ("bleu", "chrf", "chrf_pp", "loss")}
            metrics = {"config": config, "run": run, "seed": seed,
                       "val_metrics": scores, "training_time": seconds}
            write_json(run_dir / "metrics.json", metrics)
            log_scores(logger, "val", scores)
            del result, trainer

        # Step 5: Use the same report columns for new and recovered runs.
        scores = metrics["val_metrics"]
        results.append({
            "config_id": config_id, "run": run, "seed": seed,
            **{key: config[key] for key in ("r", "alpha", "dropout")},
            "stage1_bleu": config["bleu"],
            **{f"val_{key}": scores[key] for key in ("bleu", "chrf", "chrf_pp", "loss") if key in scores},
            "model_path": str(run_dir / "training" / "final_model"),
            "training_time": metrics["training_time"],
        })
    return results


# 4. Statistical analysis

def summarize_results(results: list, output_dir: Path, logger, expected_seeds: list[int], num_configs: int) -> None:
    """Choose a configuration by mean BLEU, not by its best individual seed."""
    # Step 1: Check scores and keep all runs in the detailed report.
    for row in results:
        if not row.get("failed"):
            check_scores(row, "val_", loss=True)
    df = save_run_table(results, output_dir)
    if df.empty:
        raise RuntimeError("No successful Stage 2 runs")

    # Step 2: Keep full precision when comparing averages across seeds.
    groups = df.groupby("config_id")
    summary = groups.agg(
        val_bleu_mean=("val_bleu", "mean"),
        val_bleu_std=("val_bleu", "std"),
        val_chrf_mean=("val_chrf", "mean"),
        val_loss_mean=("val_loss", "mean"),
        runs=("seed", "count"),
    )
    if "val_chrf_pp" in df:
        add_chrf_pp_summary(summary, groups, "val_chrf_pp")
    summary.to_csv(output_dir / "summary.csv")
    logger.info("\n%s", summary.to_string())

    # Step 3: Keep partial reports but never select an incomplete winner.
    completed = list(zip(df["config_id"], df["seed"]))
    expected = [(i, seed) for i in range(num_configs) for seed in expected_seeds]
    require_complete(completed, expected)

    # Step 4: Save the winning averages and one representative model path.
    best_id = summary["val_bleu_mean"].idxmax()
    scores = summary.loc[best_id]
    runs = df.loc[df["config_id"] == best_id]
    best = runs.loc[runs["val_bleu"].idxmax()]
    best_config = {
        "config_id": int(best_id),
        "r": int(best["r"]),
        "alpha": int(best["alpha"]),
        "dropout": float(best["dropout"]),
        "val_bleu_mean": float(scores["val_bleu_mean"]),
        "val_bleu_std": float(scores["val_bleu_std"]) if len(expected_seeds) > 1 else None,
        "model_path": str(best["model_path"]),
    }
    write_json(output_dir / "best_config.json", best_config, mode="x", allow_nan=False)

    logger.info("All training calls including setup and export: %.2f h", df["training_time"].sum() / 3600)
    logger.info(
        "BEST CONFIG BY VALIDATION BLEU: r=%s alpha=%s dropout=%s mean BLEU=%.4f",
        best["r"], best["alpha"], best["dropout"], scores["val_bleu_mean"],
    )


# 5. Main workflow

def main() -> None:
    # Step 1: Check the fixed subset and read the recovery option.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resume", action="store_true", help="Reuse verified seeds after interruption")
    args = parser.parse_args()
    cfg = read_config(ROOT)
    check_inputs(cfg, subset_size=cfg["experiment"]["stage2"]["train_size"])

    # Step 2: Check the Stage 1 candidates and protect existing reports.
    jobs = build_jobs(cfg)
    reports = ("best_config.json", "results.csv", "results.json", "summary.csv")
    output_dir = prepare_report(cfg, "exp4_optuna_stage2", reports, resume=args.resume)
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 4: STAGE 2 VALIDATION")

    # Step 3: Validate each candidate with every training seed.
    results = train_and_evaluate(cfg, jobs, output_dir, logger, resume=args.resume)

    # Step 4: Pass the best configuration by mean BLEU to Experiment 5.
    seeds = cfg["experiment"]["seeds"]
    summarize_results(results, output_dir, logger, seeds, len(jobs) // len(seeds))


if __name__ == "__main__":
    main()
