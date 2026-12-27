"""Shared files, logs and job checks for LoRA and PEFT."""

import argparse
import json
import logging
import math
import os
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


# Step 1: Read settings and saved results.
def read_config(project: Path = ROOT) -> dict:
    return yaml.safe_load((project / "config.yaml").read_text(encoding="utf-8"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# Step 2: Create the experiment folder and log.
def experiment_dir(cfg: dict, name: str = "", *, shared: bool = False, project: Path = ROOT) -> Path:
    root = run_root(cfg, project)
    root.mkdir(parents=True, exist_ok=True)
    # REVISION marks Pelle. Git checkouts must follow HEAD after each pull.
    revision = project / "REVISION"
    if revision.is_file():
        commit = revision.read_text(encoding="utf-8").strip()
        if commit == "git":
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
        cfg = dict(cfg, release_commit=commit)
    _save_or_check_config(root / "config.json", cfg)
    if not name:
        return root

    folder = root / name
    folder.mkdir(exist_ok=shared)
    return folder


def get_logger(output_dir: Path, log_file: str = "experiment.log") -> logging.Logger:
    path = output_dir / log_file
    logger = logging.getLogger(str(path.resolve()))
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


# Step 3: Save results in the new run folder.
def write_json(path: Path, data, *, mode="w", **options) -> None:
    # Serialize first so a rejected value cannot leave an empty result file.
    body = json.dumps(data, indent=2, **options)
    with path.open(mode, encoding="utf-8") as file:
        file.write(body)


def save_run_table(results, output_dir: Path, name="results", *, columns=None) -> pd.DataFrame:
    """Save every row, but use only successful runs for statistics."""
    # Keep the original CSV header when reviewing an older grid.
    if columns and "val_chrf" in columns and any("val_chrf_pp" in row for row in results):
        columns = list(columns)
        columns.insert(columns.index("val_chrf") + 1, "val_chrf_pp")
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output_dir / f"{name}.csv", index=False)
    write_json(output_dir / f"{name}.json", results)

    if "failed" in df:
        return df.loc[~df["failed"].isin([True])]
    return df


def add_chrf_pp_summary(summary, groups, column):
    """Never average just the available seeds in a partially archived group."""
    scores = groups[column].agg(["mean", "std", "count"])
    complete = scores["count"] == groups.size()
    summary[f"{column}_mean"] = scores["mean"].where(complete)
    summary[f"{column}_std"] = scores["std"].where(complete)


# LoRA experiments 1 and 2: grid jobs and summaries.
def parse_job_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--job_id", type=int, help="Run one job (zero-based)")
    mode.add_argument("--summarize", action="store_true", help="Summarize without training")
    parser.add_argument("--input-dir", type=Path, help="Archived jobs for --summarize")

    args = parser.parse_args()
    if args.input_dir and not args.summarize:
        parser.error("--input-dir requires --summarize")
    return args


def select_jobs(jobs: list, job_id: int | None) -> list:
    if not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("Expected a non-empty grid of distinct jobs")
    if job_id is None:
        return jobs
    if not 0 <= job_id < len(jobs):
        raise ValueError(f"Invalid job index: {job_id}")
    return [jobs[job_id]]


def prepare_experiment(cfg, project: Path, name: str, args) -> tuple[Path, logging.Logger]:
    folder = experiment_dir(cfg, name, shared=True, project=project)
    if args.job_id is None:
        report = "archive_review" if args.input_dir else "summaries"
        check_run_dirs([folder / report])
        log_file = "experiment.log"
    else:
        log_file = f"job_{args.job_id}.log"

    logs = folder / "job_logs"
    logs.mkdir(exist_ok=True)
    return folder, get_logger(logs, log_file)


def metrics_files(folder: Path, pattern: str) -> list[Path]:
    flat = list(folder.glob(pattern))
    nested = list((folder / "raw_runs").glob(pattern))
    if flat and nested:
        raise ValueError("Ambiguous metrics: specify the exact raw_runs folder")
    return sorted(nested or flat)


# Optuna: use the same configuration identity in both stages and the same rule in plots.
def lora_key(row: dict) -> tuple:
    """Treat floating-point variants of the same dropout step as one setting."""
    return row["r"], row["alpha"], round(row["dropout"], 10)


def dominates(left, right) -> bool:
    """Prefer a BLEU/chrF pair only if it improves one score without lowering the other."""
    return (left[0] >= right[0] and left[1] >= right[1]
            and (left[0] > right[0] or left[1] > right[1]))


# Shared checks for LoRA and PEFT.
def run_root(cfg: dict | None = None, project: Path = ROOT) -> Path:
    """Resolve the same batch for training, evaluation and plots."""
    if cfg is None:
        cfg = read_config(project)
    # Step 1: Keep the study and batch separate from historical results.
    family = cfg.get("study", "lora")
    batch = Path(cfg["paths"]["output_dir"])
    if family not in ("lora", "peft") or batch.parent != Path("outputs", family, "runs"):
        raise ValueError(f"Choose a new output directory under outputs/{family}/runs/<run_id>")

    # Step 2: Pelle stores both studies next to the code, never inside it.
    runs = project / batch.parent
    external = os.getenv("MT_OIL_OUTPUT_ROOT")
    if (project / "REVISION").is_file():
        storage = project.parent / "mt_oil_no_runs"
        runs = storage / family
        if project.name != "mt_oil_no" or not runs.is_dir() or storage.is_symlink() or runs.is_symlink():
            raise RuntimeError(f"Check the Pelle code and result directories: {project}, {runs}")
    elif external:
        runs = Path(external) / family
    runs = runs.resolve()
    path = runs / batch.name
    if path.resolve() != path:
        raise ValueError(f"Run must stay inside {runs}")
    return path


def check_run_dirs(paths) -> None:
    seen = set()
    for path in paths:
        if path in seen:
            raise ValueError(f"Duplicate job: {path}")
        if path.exists():
            raise FileExistsError(path)
        seen.add(path)


# LoRA experiments 4-6: resume whole jobs, never optimizer steps.
def prepare_report(cfg, name, reports, *, resume, method=None):
    """Allow an interrupted experiment to continue, but never replace a report."""
    folder = run_root(cfg) / name
    if resume and folder.exists() and not (folder.parent / "config.json").is_file():
        raise FileNotFoundError(f"Cannot verify the original configuration: {folder}")
    folder = experiment_dir(cfg, name, shared=resume or method is not None)
    if method is not None:
        folder = folder / method
        folder.mkdir(exist_ok=resume)
    check_run_dirs(folder / filename for filename in reports)
    return folder


def job_attempt(folder: Path) -> tuple[Path, Path]:
    """Return the original job path and the next retry path for this attempt."""
    name, _, suffix = folder.name.rpartition("_retry_")
    if not suffix.isdecimal() or not name or suffix.startswith("0"):
        name, suffix = folder.name, "0"
    return folder.with_name(name), folder.with_name(f"{name}_retry_{int(suffix) + 1}")


def resume_job(folder: Path, filename: str, settings: dict, sizes: tuple) -> tuple[Path, dict | None]:
    """Keep unfinished work intact and never reuse a job with conflicting records."""
    while folder.exists():
        _, retry = job_attempt(folder)
        path = folder / filename
        if path.is_file() and (folder / "evaluation/cost.json").is_file():
            saved = read_json(path)
            if not saved.get("failed"):
                if retry.exists():
                    raise ValueError(f"Unexpected retry after a completed job: {folder}")
                check_phase_costs(folder, saved, settings, sizes)
                return folder, saved
        folder = retry
    return folder, None


def check_phase_costs(folder, saved, settings, sizes):
    """Verify both phase records against the requested job and its scores."""
    from scripts.evaluation.base_evaluator import check_scores

    # Step 1: Match the validation scores and training settings.
    check_scores(saved, "val_", loss=True)
    train, val, test = sizes
    costs = read_json(folder / "training/cost.json")
    expected = {key: settings[key] for key in (
        "seed", "learning_rate", "fp16", "r", "alpha", "dropout", "target_modules"
    ) if key in settings}
    expected.update(status="completed", train_samples=train, validation_samples=val,
                    final_export=settings["save_final_model"],
                    val_bleu=saved["val_bleu"], val_chrf=saved["val_chrf"])
    if "train_validation_seconds" in saved:
        expected["train_validation_seconds"] = saved["train_validation_seconds"]
    if (saved["seed"] != settings["seed"] or costs.get("val_chrf_pp") != saved.get("val_chrf_pp")
            or any(costs.get(k) != v for k, v in expected.items())):
        raise ValueError(f"Training settings, costs and scores disagree: {folder}")

    # Step 2: Match test scores and split size without scoring translations again.
    check_scores(saved, "test_")
    scores = read_json(folder / "evaluation/cost.json")
    if (scores["status"] != "completed" or scores["seed"] != saved["seed"]
            or scores["sample_count"] != test or scores["test_bleu"] != saved["test_bleu"]
            or scores["test_chrf"] != saved["test_chrf"]
            or scores.get("test_chrf_pp") != saved.get("test_chrf_pp")
            or scores["use_comet"] != (saved.get("test_comet") is not None)
            or scores.get("test_comet") != saved.get("test_comet")):
        raise ValueError(f"Test costs and scores disagree: {folder}")
    for seconds in (costs["training_wall_seconds"], costs["train_validation_seconds"],
                    scores["evaluation_wall_seconds"]):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid phase time: {folder}")

    # Step 3: Full fine-tuning has no final export. LoRA must have usable weights.
    if settings["save_final_model"]:
        model = folder / "training/final_model"
        weights = [model / "adapter_model.safetensors", model / "adapter_model.bin"]
        if not (model / "adapter_config.json").is_file() or not any(
                path.is_file() and path.stat().st_size for path in weights):
            raise ValueError(f"Incomplete LoRA export: {folder}")


def require_complete(actual, expected) -> None:
    actual, expected = list(actual), list(expected)
    found, planned = set(actual), set(expected)
    if not planned or len(planned) != len(expected):
        raise ValueError("Expected a non-empty grid of distinct jobs")
    if found != planned:
        raise ValueError(f"Missing: {planned - found}. Extra: {found - planned}")
    if len(actual) != len(found):
        raise ValueError("Duplicate job results")


def _save_or_check_config(snapshot: Path, cfg: dict) -> None:
    # The separate PEFT grid is not part of a LoRA run.
    settings = {key: value for key, value in cfg.items() if key != "peft"}
    body = json.dumps(settings, indent=2, allow_nan=False)

    # The first job creates config.json without overwriting an existing file.
    with suppress(FileExistsError), snapshot.open("x", encoding="utf-8") as file:
        file.write(body)
        return

    # Other jobs wait up to five seconds for the first job to finish writing.
    for _ in range(50):
        with suppress(json.JSONDecodeError):
            if read_json(snapshot) != settings:
                raise RuntimeError("Configuration or release changed. Choose a new output_dir for this study.")
            return
        time.sleep(0.1)
    raise RuntimeError(f"Incomplete configuration snapshot: {snapshot}")
