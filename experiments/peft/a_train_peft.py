"""PEFT A: Train and evaluate one PEFT configuration.

Input:
    A method, configuration and seed from peft_config.py.
    NPD train/validation/test, Equinor test and the NPD glossary.
Output under {method}/{config_id}/seed_{seed}/:
    training/                  Checkpoints, final model if requested and training cost
    *_predictions.json         Translations in test-set order
    npd/, equinor/             Evaluation cost for each test
    result.json or failed.json Scores or error, with the run settings
"""

import argparse
import hashlib
import os
import platform
import subprocess
import sys
import time
import traceback
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.peft_config import (
    ALL_METHODS, BACKBONES, BASELINES, BY_FOLDER, DOMAIN_METRICS, GRID, ROOT,
    diagnostic_jobs, read_config, robustness_config,
)
from scripts.data.data_loader import DataManager, check_inputs
from scripts.evaluation.base_evaluator import check_scores, log_scores
from scripts.experiment import experiment_dir, get_logger, read_json, write_json as save_json
from scripts.runtime_cost import finish_cost, log_cost, start_cost


# Never replace existing PEFT artifacts or publish non-finite scores.
write_json = partial(save_json, mode="x", ensure_ascii=False, allow_nan=False)


def input_records(cfg, job):
    """Fingerprint the exact inputs used for training or frozen evaluation."""
    files = cfg["data"] if job["method"] != "zero_shot" else {"test": cfg["data"]["test"]}
    root = ROOT / cfg["paths"]["data_dir"]
    return {
        key: {"path": name, "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
        for key, name in {**files, **cfg["evaluation"]}.items()
    }


def run_metadata(cfg, job, settings, comet):
    """Record the effective backbone, job settings and local edits."""
    # Step 1: Release bundles may not include a Git checkout.
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
        changes = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain", "--", "experiments/peft",
             "scripts", "config.yaml", "Environment.yml"], cwd=ROOT, stderr=subprocess.DEVNULL,
        )
        git = {"commit": commit, "code_modified": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        git = {"commit": None, "code_modified": None}

    # Step 2: Record installed versions, not just the intended environment.
    versions = {"python": platform.python_version()}
    for package in ("torch", "transformers", "peft", "accelerate", "datasets", "evaluate",
                    "sacrebleu", "numpy", "adapters", "unbabel-comet"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    # Step 3: Keep the inputs and settings with every result.
    return {
        "git": git, "versions": versions, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "model": cfg["model"], "settings": settings, "comet": comet, "data": input_records(cfg, job),
        "scoring": cfg["scoring"],
        "config_sha256": hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest(),
    }


def get_trainer(method, cfg):
    from scripts.model.adapter_trainer import AdapterTrainer
    from scripts.model.full_trainer import BitFitTrainer, FullTrainer
    from scripts.model.ia3_trainer import IA3Trainer
    from scripts.model.lora_trainer import LoRATrainer
    from scripts.model.prefix_trainer import PrefixTrainer

    trainers = {
        "lora": LoRATrainer, "prefix": PrefixTrainer, "ia3": IA3Trainer,
        "bitfit": BitFitTrainer, "adapter": AdapterTrainer,
        "full_ft": FullTrainer, "zero_shot": FullTrainer,
    }
    return trainers[method].from_config(cfg)


def make_train_config(cfg, run_dir, job):
    """Match the original step-based validation and checkpoint schedule."""
    from scripts.model.base_trainer import training_defaults

    settings = training_defaults(cfg, run_dir, job["seed"])
    if job["method"] == "full_ft":
        settings.update(fp16=cfg["baselines"]["full_ft"]["fp16"], save_final_model=False)
    settings.update(job["parameters"])
    return settings


def train_one(cfg, job, trainer, settings, logger):
    # Step 1: Pair every method on the same 8K subset for a given seed.
    size = cfg["experiment"]["train_size"]
    train, val = DataManager(cfg).load_train_val(None if size == "full" else size, seed=job["seed"])
    train_data, val_data = train.to_list(), val.to_list()

    # Step 2: Keep the historical end-to-end timer alongside the shared cost record.
    start = time.perf_counter()
    result = trainer.train(train_data, val_data, settings)
    seconds = time.perf_counter() - start
    cost = result["cost"]
    log_cost(logger, cost)
    log_scores(logger, "val", result)
    return result["model"], {
        "train_size": len(train),
        "validation": {key: result[key] for key in ("bleu", "chrf", "chrf_pp", "loss")},
        "training_time_seconds": seconds,
        "parameter_counts": parameter_counts(cost["trainable_parameters"], cost["total_parameters"]),
    }


def parameter_counts(trainable, total):
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": 100 * trainable / total,
    }


def zero_shot(trainer, seed):
    """Reuse the tokenizer and generation loop without initializing a trainable model."""
    from transformers import set_seed

    set_seed(seed)
    model = trainer.load_frozen_backbone()
    trainer.configure_generation(model)
    return model, {
        "train_size": 0,
        "validation": dict(bleu=None, chrf=None, chrf_pp=None, loss=None),
        "training_time_seconds": 0.0,
        "parameter_counts": parameter_counts(0, sum(p.numel() for p in model.parameters())),
    }


def evaluate_tests(cfg, trainer, model, settings, run_dir, logger, comet):
    from scripts.data.dataset import TranslationDataset
    from scripts.evaluation.base_evaluator import BaseEvaluator, get_texts, translate_and_score
    from scripts.evaluation.terminology_metrics import domain_scores, load_term_pairs

    data = ROOT / cfg["paths"]["data_dir"]
    terms = load_term_pairs(data / cfg["evaluation"]["glossary"])
    evaluator = BaseEvaluator(use_comet=comet)
    tests = {}
    test_files = {"npd": cfg["data"]["test"], "equinor": cfg["evaluation"]["equinor"]}
    for name, filename in test_files.items():
        # Step 1: Translate in file order for paired bootstrap comparisons.
        dataset = TranslationDataset.from_file(data / filename, trainer.src_lang, trainer.tgt_lang)
        texts = get_texts(dataset)
        sources, references = texts
        timer = start_cost()
        scores, predictions = translate_and_score(trainer, model, dataset, settings, evaluator, texts)

        # Step 2: Add PEFT-only terminology and number scores.
        scores.update(domain_scores(sources, predictions, terms, scoring=cfg["scoring"]))
        if comet and scores.get("comet") is None:
            logger.warning("%s: COMET unavailable; keeping predictions and other scores", name)
        tests[name] = scores
        rows = [dict(source=s, reference=r, prediction=p)
                for s, r, p in zip(sources, references, predictions, strict=True)]
        write_json(run_dir / f"{name}_predictions.json", rows)
        cost = finish_cost(timer, run_dir / name / "cost.json", scope="test_and_prediction_save",
                           time_key="evaluation_wall_seconds", sample_count=len(rows), seed=settings["seed"])
        log_scores(logger, name, scores)
        log_cost(logger, cost)
    return tests


def job_directory(cfg, job, folder):
    """Check inputs before reserving a new job directory."""
    size = cfg["experiment"]["train_size"]
    inputs = list(cfg["evaluation"].values())
    if job["method"] == "zero_shot":
        inputs.append(cfg["data"]["test"])
    else:
        check_inputs(cfg, include_test=True, subset_size=None if size == "full" else size)
    for name in inputs:
        path = ROOT / cfg["paths"]["data_dir"] / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if not path.stat().st_size:
            raise ValueError(f"Empty input: {path}")

    run_dir = experiment_dir(cfg, folder, shared=True) / job["method"]
    if job["method"] not in ("zero_shot", "full_ft"):
        run_dir /= job["config_id"]
    run_dir /= f"seed_{job['seed']}"
    return run_dir


def check_training_record(run_dir, result, job, cfg):
    """Match the effective settings and input fingerprints, not just the job ID."""
    path = run_dir / "result.json"
    metadata = result.get("metadata", {})
    if metadata.get("model") != cfg["model"] or metadata.get("scoring") != cfg["scoring"]:
        raise ValueError(f"Model or scoring protocol changed: {path}")
    if metadata.get("settings") != make_train_config(cfg, run_dir, job):
        raise ValueError(f"Training settings changed: {path}")
    if metadata.get("data") != input_records(cfg, job):
        raise ValueError(f"Input files changed: {path}")
    if "config_id" in job and result.get("parameters") != job["parameters"]:
        raise ValueError(f"Parameters changed: {path}")
    if job["method"] == "zero_shot":
        if result.get("train_size") != 0:
            raise ValueError(f"Expected a frozen baseline: {path}")
        return

    check_scores(result["validation"], loss=True)
    cost = read_json(run_dir / "training" / "cost.json")
    size = cfg["experiment"]["train_size"]
    if size != "full" and result["train_size"] != size:
        raise ValueError(f"Training size changed: {path}")
    expected = dict(job["parameters"], status="completed", seed=job["seed"], train_samples=result["train_size"])
    if any(cost.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training cost does not match the job: {path}")


def check_completed_job(run_dir, job, cfg, comet):
    """Skip a previous run only if its scores and both prediction files are complete."""
    # Step 1: A failed or interrupted job needs inspection, not an automatic retry.
    path = run_dir / "result.json"
    if (run_dir / "failed.json").exists() or not path.is_file():
        raise FileExistsError(f"Unfinished job, kept for inspection: {run_dir}")
    result = read_json(path)
    method = result.get("method", result.get("baseline"))
    expected = job["method"], job.get("config_id"), job["seed"]
    if (method, result.get("config_id"), result.get("seed")) != expected:
        raise ValueError(f"Result does not match the requested job: {path}")

    # Step 2: Verify training and data before trusting the saved translations.
    check_training_record(run_dir, result, job, cfg)

    # Step 3: Require both evaluations. Missing COMET can be added in Step D.
    for test in ("npd", "equinor"):
        scores = result["tests"][test]
        check_scores(scores)
        for key in DOMAIN_METRICS:
            if type(scores.get(key)) not in (int, float) or not 0 <= scores[key] <= 1:
                raise ValueError(f"Invalid {test} {key}: {path}")
        if comet and scores.get("comet") is None:
            raise ValueError(f"Missing {test} COMET. Run Step D on the saved predictions: {path}")
        cost = read_json(run_dir / test / "cost.json")
        rows = read_json(run_dir / f"{test}_predictions.json")
        if (cost["status"] != "completed" or cost["seed"] != job["seed"]
                or not isinstance(rows, list) or not rows or len(rows) != cost["sample_count"]):
            raise ValueError(f"Incomplete {test} predictions: {run_dir}")
        for row in rows:
            if not all(isinstance(row.get(key), str) for key in ("source", "reference", "prediction")):
                raise ValueError(f"Invalid {test} prediction: {run_dir}")


def run_job(cfg, job, folder, *, comet=False):
    # Step 1: Select the backbone before checking or recording the job.
    is_robustness = folder not in (GRID, BASELINES)
    if is_robustness:
        cfg = robustness_config(cfg, folder)
    run_dir = job_directory(cfg, job, folder)
    if run_dir.exists():
        check_completed_job(run_dir, job, cfg, comet)
        print(f"Already completed: {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = get_logger(run_dir, "run.log")

    # Step 2: Record the actual backbone and job settings before model setup.
    logger.info("Starting %s", job)
    metadata = {}
    try:
        settings = make_train_config(cfg, run_dir, job)
        metadata = run_metadata(cfg, job, settings, comet)

        # Step 3: Train one model or use the frozen zero-shot baseline.
        trainer = get_trainer(job["method"], cfg)
        if job["method"] == "zero_shot":
            model, result = zero_shot(trainer, job["seed"])
        else:
            model, result = train_one(cfg, job, trainer, settings, logger)

        # Step 4: Write result.json only after both prediction files are complete.
        result["tests"] = evaluate_tests(cfg, trainer, model, settings, run_dir, logger, comet)
        result["metadata"] = metadata
        if folder == BASELINES or job["method"] == "zero_shot":
            result.update(baseline=job["method"], seed=job["seed"])
        else:
            result.update(job)
        if is_robustness:
            result.update(backbone=BY_FOLDER[folder].label, model_name=cfg["model"]["pretrained"])
        write_json(run_dir / "result.json", result)
    except Exception as exc:
        write_json(run_dir / "failed.json", dict(job=job, metadata=metadata, error=str(exc),
                                                 traceback=traceback.format_exc()))
        raise


def parse_args(robustness):
    description = "PEFT C: Repeat the LoRA grid on M2M100 or OPUS-MT." if robustness else __doc__
    parser = argparse.ArgumentParser(description=description)
    if robustness:
        parser.add_argument("--backbone", choices=[k for k in BACKBONES if k != "nllb"], default="m2m100")
    parser.add_argument("--method", choices=["lora"] if robustness else ALL_METHODS)
    parser.add_argument("--config-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--job-id", "--job_id", type=int)
    parser.add_argument("--include-adapter", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--write-jobs", action="store_true")
    parser.add_argument("--comet", action="store_true")
    return parser.parse_args()


def build_jobs(cfg, args, folder):
    methods = ALL_METHODS
    if args.method or folder != GRID:
        methods = (args.method or "lora",)
    jobs = diagnostic_jobs(cfg["experiment"]["seeds"], methods, grids=cfg["methods"])
    if folder != GRID:
        for job in jobs:
            job["backbone"] = BY_FOLDER[folder].label

    return jobs


def select_job(jobs, args):
    if args.job_id is not None:
        if not 0 <= args.job_id < len(jobs) or args.config_id or args.seed is not None:
            raise ValueError(f"Use one job index from 0 to {len(jobs) - 1} without --config-id or --seed")
        return jobs[args.job_id]
    matches = [j for j in jobs if j["config_id"] == args.config_id and j["seed"] == args.seed]
    if len(matches) != 1:
        raise ValueError("Choose --job-id or a registered --config-id and --seed")
    return matches[0]


def main(*, robustness=False):
    # Step 1: Select the original grid or a single method's 12-job array.
    args = parse_args(robustness)
    folder = BACKBONES[args.backbone].folder if robustness else GRID
    cfg = read_config()
    jobs = build_jobs(cfg, args, folder)

    # Step 2: Export the plan without loading models.
    if args.write_jobs:
        root = experiment_dir(cfg)
        plan = BY_FOLDER[folder].plan
        if folder == GRID and args.method:
            plan = f"diagnostic_jobs_{args.method}.json"
        write_json(root / plan, jobs)
        return

    # Step 3: Train and score the selected job.
    job = select_job(jobs, args)
    run_job(cfg, job, folder, comet=args.comet)


if __name__ == "__main__":
    main()
