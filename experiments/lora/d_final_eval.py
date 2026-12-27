"""Experiment 5: Final evaluation

Research question:
    How well does the selected LoRA configuration translate unseen test sentences?

Input:
    Experiment 4's best_config.json (or --r, --alpha and --dropout together).
    Each seed uses the full training split. Validation selects the checkpoint.

Output under exp5_final_eval/:
    seed_{seed}/  Adapter, training and evaluation costs, results.json and test_predictions.json
    all_results.csv, all_results.json  Scores across seeds
"""

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import BaseEvaluator, check_bleu, get_texts, log_scores, translate_and_score
from scripts.experiment import (
    get_logger, prepare_report, read_config, read_json, resume_job, run_root, save_run_table, write_json,
)
from scripts.runtime_cost import finish_cost, log_cost, start_cost


# 1. Command-line options and LoRA configuration

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--r", type=int)
    parser.add_argument("--alpha", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--resume", action="store_true", help="Reuse verified seeds after interruption")
    return parser.parse_args()


def load_lora(cfg, r=None, alpha=None, dropout=None):
    """Use one configuration for all seeds. Never mix overrides with the Stage 2 winner."""
    if r is None and alpha is None and dropout is None:
        path = run_root(cfg) / "exp4_optuna_stage2" / "best_config.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Run Stage 2 or specify --r --alpha --dropout.")
        best = read_json(path)
        check_bleu(best["val_bleu_mean"])
        r, alpha, dropout = best["r"], best["alpha"], best["dropout"]
    elif None in (r, alpha, dropout):
        raise ValueError("Supply all of --r --alpha --dropout or none")

    if r <= 0 or alpha <= 0 or not 0 <= dropout < 1:
        raise ValueError("Invalid LoRA configuration")
    return {"r": r, "alpha": alpha, "dropout": dropout}


# 2. Checks for --resume only

def check_saved_result(folder, saved, lora, sizes, texts):
    """resume_job already checks the adapter, scores and cost files."""
    if saved["configuration"] != lora or saved["dataset_sizes"] != sizes:
        raise ValueError(f"LoRA configuration or split sizes changed: {folder}")

    comet = saved["test_comet"]
    if (saved["comet_status"] == "ok") != (comet is not None):
        raise ValueError(f"Inconsistent COMET result: {folder}")
    if comet is not None and not math.isfinite(comet):
        raise ValueError(f"Invalid COMET score: {folder}")

    # A test set can have the same size but different sentences or ordering.
    predictions = read_json(folder / "test_predictions.json")
    sources, references = texts
    for row, source, reference in zip(predictions, sources, references, strict=True):
        if (row["source"], row["reference"]) != (source, reference) or not isinstance(row["prediction"], str):
            raise ValueError(f"Test predictions do not match the test split: {folder}")


# 3. Train and evaluate one seed

def train_and_evaluate(cfg, lora, seed, data, evaluator, output_dir, logger, *, resume=False):
    """Fit a fresh adapter, then translate the test set with the best checkpoint."""
    from scripts.model.lora_trainer import LoRATrainer, lora_settings

    # Step 1: Prepare this seed's folder or reuse a verified result.
    train, val, test, texts = data
    sizes = {"train": len(train), "val": len(val), "test": len(test)}
    folder = output_dir / f"seed_{seed}"
    settings = lora_settings(cfg, folder, seed, **lora)
    settings["save_total_limit"] = 2
    if resume:
        folder, saved = resume_job(folder, "results.json", settings, tuple(sizes.values()))
        if saved is not None:
            check_saved_result(folder, saved, lora, sizes, texts)
            logger.info("Reusing completed seed %d: %s", seed, folder)
            return saved
        settings["output_dir"] = str(folder / "training")

    # Step 2: Train on all pairs. Only validation selects the checkpoint.
    folder.mkdir(parents=True, exist_ok=False)
    trainer = LoRATrainer.from_config(cfg)
    result = trainer.train(train, val, settings)
    log_cost(logger, result["cost"])
    log_scores(logger, "val", result)

    # Step 3: Time translation, scoring and saving the predictions together.
    timer = start_cost()
    scores, translations = translate_and_score(
        trainer, result["model"], test, settings, evaluator, texts
    )
    comet = scores.get("comet")
    if comet is None:
        logger.warning("COMET unavailable for seed %s; keeping predictions and other scores", seed)
    log_scores(logger, "test", scores)
    logger.info("test COMET=%s", comet)

    # Step 4: Save the scores and aligned translations for error analysis.
    metrics = {
        "seed": seed,
        "configuration": lora,
        "val_bleu": result["bleu"],
        "val_chrf": result["chrf"],
        "val_chrf_pp": result["chrf_pp"],
        "val_loss": result["loss"],
        "test_bleu": scores["bleu"],
        "test_chrf": scores["chrf"],
        "test_chrf_pp": scores["chrf_pp"],
        "test_comet": comet,
        "comet_status": scores.get("comet_status", "ok" if comet is not None else "unavailable"),
        "dataset_sizes": sizes,
    }
    write_json(folder / "results.json", metrics)
    sources, references = texts
    predictions = [
        {"source": source, "prediction": prediction, "reference": reference}
        for source, prediction, reference in zip(sources, translations, references, strict=True)
    ]
    write_json(folder / "test_predictions.json", predictions, ensure_ascii=False)

    cost = finish_cost(
        timer, folder / "evaluation" / "cost.json",
        scope="test_generation_metrics_and_prediction_save", time_key="evaluation_wall_seconds",
        seed=seed, sample_count=len(sources), use_comet=comet is not None,
        test_comet=comet, test_bleu=scores["bleu"], test_chrf=scores["chrf"], test_chrf_pp=scores["chrf_pp"],
    )
    log_cost(logger, cost)
    return metrics


# 4. Results across seeds

def summarize_results(results, output_dir, logger):
    """Keep every seed in the table. Average only available scores."""
    df = save_run_table(results, output_dir, "all_results")
    metrics = [("test_bleu", "BLEU: ", 4), ("test_chrf", "chrF: ", 2),
               ("test_chrf_pp", "chrF++:", 2), ("test_comet", "COMET:", 4)]
    for metric, label, digits in metrics:
        if metric not in df or df[metric].isna().all():
            logger.info("Test %s unavailable (n=0)", label)
            continue
        scores = df[metric].dropna()
        score = f"{scores.mean():.{digits}f}"
        if len(scores) > 1:
            score += f" ± {scores.std():.{digits}f}"
        logger.info("Test %s %s (n=%d)", label, score, len(scores))
    logger.info("Results saved to %s", output_dir)


# 5. Main workflow

def main():
    # Step 1: Read the Stage 2 winner or a complete command-line override.
    args = parse_args()
    cfg = read_config(ROOT)
    check_inputs(cfg, include_test=True)
    lora = load_lora(cfg, args.r, args.alpha, args.dropout)

    # Step 2: Protect previous reports and load the same data once for all seeds.
    reports = ("all_results.csv", "all_results.json")
    output_dir = prepare_report(cfg, "exp5_final_eval", reports, resume=args.resume)
    logger = get_logger(output_dir)
    logger.info("EXPERIMENT 5: FINAL EVALUATION")
    train, val, test = DataManager(cfg).load_splits(include_test=True)
    data = (train.to_list(), val.to_list(), test, get_texts(test))
    evaluator = BaseEvaluator(use_comet=True)
    logger.info("Train: %d | Val: %d | Test: %d", len(train), len(val), len(test))

    # Step 3: Fit one independent adapter per seed using the same LoRA settings.
    results = []
    for seed in cfg["experiment"]["seeds"]:
        logger.info("Seed %d | LoRA: %s", seed, lora)
        result = train_and_evaluate(
            cfg, lora, seed, data, evaluator, output_dir, logger, resume=args.resume
        )
        results.append(result)

    # Step 4: Report the mean and sample standard deviation across seeds.
    logger.info("SUMMARY")
    summarize_results(results, output_dir, logger)


if __name__ == "__main__":
    main()
