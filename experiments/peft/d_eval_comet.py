"""PEFT D: Score saved NPD and Equinor translations with COMET.

Input:
    Saved predictions for one or all backbones and seeds.
Output:
    Representative COMET scores in CSV and JSON in the report directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.peft_config import (
    ALL_METHODS, BACKBONES, BASELINES, GRID, backbone_option, diagnostic_jobs,
    read_config, selected_backbones, study_paths,
)
from scripts.evaluation.base_evaluator import BaseEvaluator
from scripts.experiment import check_run_dirs, read_json


def prediction_tasks(source, seed, grids, *, strict=True, zero_seed=42, folder=GRID):
    methods = ALL_METHODS if folder == GRID else ("lora",)
    for job in diagnostic_jobs([seed], methods, grids=grids):
        method, config = job["method"], job["config_id"]
        yield from test_files(source / folder / method / config, "peft", method, config, seed, strict)
    if folder == GRID:
        yield from test_files(source / BASELINES / "full_ft", "baseline", "full_ft", "full_ft", seed, strict)
    if seed == zero_seed:
        base = BASELINES if folder == GRID else folder
        yield from test_files(source / base / "zero_shot", "baseline", "zero_shot", "zero_shot", seed, strict)


def test_files(folder, system, method, config, seed, strict):
    job = folder / f"seed_{seed}"
    if not (job / "result.json").is_file() or (job / "failed.json").exists():
        if strict:
            raise ValueError(f"Unfinished job: {job}")
        return
    for test in ("npd", "equinor"):
        path = job / f"{test}_predictions.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        yield dict(system_type=system, method=method, config_id=config, seed=seed, test=test, path=path)


def compute_comet_for_file(task: Dict, evaluator: BaseEvaluator, aligned: dict) -> Dict:
    rows = read_json(task["path"])
    sources = [row["source"] for row in rows]
    predictions = [row["prediction"] for row in rows]
    references = [row["reference"] for row in rows]
    if not rows or aligned.setdefault(task["test"], (sources, references)) != (sources, references):
        raise ValueError(f"Empty or misaligned predictions: {task['path']}")
    comet = evaluator.compute_comet(sources, predictions, references, keep_sentences=True)

    return {
        **{key: task[key] for key in ("system_type", "method", "config_id", "seed", "test")},
        **comet,
        "n_sentences": len(rows),
        "prediction_file": str(task["path"]),
        "sha256": hashlib.sha256(task["path"].read_bytes()).hexdigest(),
    }


def report_name(seed):
    return "representative_comet" if seed == 42 else f"representative_comet_{seed}"


def saved_scores(reports, folder, seeds):
    """Index Step D results without loading a COMET model."""
    scores = {}
    for seed in seeds:
        path = reports / folder / f"{report_name(seed)}.json"
        if not path.exists():
            continue
        for row in read_json(path):
            if "sha256" not in row:
                continue  # Historical reports cannot verify the prediction version.
            key = row["method"], row["config_id"], seed, row["test"]
            if row["seed"] != seed or key in scores or row["comet_status"] != "ok":
                raise ValueError(f"Invalid COMET result in {path}: {key}")
            scores[key] = row
    return scores


def check_prediction(path, score):
    if hashlib.sha256(path.read_bytes()).hexdigest() != score["sha256"]:
        raise ValueError(f"COMET predictions changed: {path}")


def parse_args(seeds):
    """Score the first configured seed unless another seed or all seeds are requested."""
    parser = argparse.ArgumentParser(description=__doc__)
    backbone_option(parser)
    parser.add_argument("--archive", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed", type=int, choices=seeds, default=seeds[0])
    selection.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--include-adapter", action="store_true", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="Require every job (default)")
    mode.add_argument("--preview", action="store_true", help="Score finished jobs in a separate preview folder")
    return parser.parse_args()


def save_scores(reports, name, seed, rows):
    """Keep sentence scores in JSON for Bootstrap and summary scores in CSV."""
    import pandas as pd

    if not rows or any(row["comet"] is None for row in rows):
        raise RuntimeError(f"No complete COMET scores for {name}, seed {seed}")

    output = reports / BACKBONES[name].folder / report_name(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    check_run_dirs([output.with_suffix(".json"), output.with_suffix(".csv")])
    with output.with_suffix(".json").open("x", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)
    table = pd.DataFrame(rows).drop(columns="sentence_scores")
    table.to_csv(output.with_suffix(".csv"), mode="x", index=False)
    print(f"{name}, seed {seed}: scored {len(rows)} files")


def plan_scores(cfg, args, source, reports):
    """Check all requested seeds before loading COMET or saving any scores."""
    seeds = cfg["experiment"]["seeds"]
    selected = seeds if args.all_seeds else [args.seed]
    batches = list(product(selected_backbones(args.backbone), selected))

    # Step 1: Check the entire formal batch, including the last seed.
    if not args.preview:
        check_run_dirs(reports / BACKBONES[name].folder / f"{report_name(seed)}.{ext}"
                       for name, seed in batches for ext in ("json", "csv"))

    # Step 2: Keep previews separate as more jobs finish for the same seed.
    for name, seed in batches:
        tasks = list(prediction_tasks(source, seed, cfg["methods"], strict=not args.preview,
                                      zero_seed=seeds[0], folder=BACKBONES[name].folder))
        if not tasks:
            raise ValueError(f"No finished jobs for {name}, seed {seed}")
        target = reports
        if args.preview:
            target = reports / "preview" / f"jobs_{len(tasks) // 2}"
            output = target / BACKBONES[name].folder / report_name(seed)
            check_run_dirs([output.with_suffix(".json"), output.with_suffix(".csv")])
        yield target, name, seed, tasks


def main():
    # Step 1: Select the saved predictions and seeds.
    cfg = read_config()
    args = parse_args(cfg["experiment"]["seeds"])
    source, reports = study_paths(cfg, args.archive)

    # Step 2: Check every output before loading the shared COMET model.
    batches = list(plan_scores(cfg, args, source, reports))
    evaluator = BaseEvaluator(use_comet=True)
    aligned = {}

    # Step 3: Score both test sets and save one report per backbone and seed.
    for target, name, seed, tasks in batches:
        rows = [compute_comet_for_file(task, evaluator, aligned) for task in tasks]
        save_scores(target, name, seed, rows)


if __name__ == "__main__":
    main()
