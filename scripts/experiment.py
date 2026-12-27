"""Shared files, logs and job checks for LoRA and PEFT."""

import argparse
import json
import logging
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
def write_json(path: Path, data) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_run_table(results, output_dir: Path, name="results", *, columns=None) -> pd.DataFrame:
    """Save every row, but use only successful runs for statistics."""
    df = pd.DataFrame(results, columns=columns)
    df.to_csv(output_dir / f"{name}.csv", index=False)
    write_json(output_dir / f"{name}.json", results)

    if "failed" in df:
        return df.loc[~df["failed"].isin([True])]
    return df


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
