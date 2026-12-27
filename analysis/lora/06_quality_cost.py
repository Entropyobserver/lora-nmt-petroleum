"""Join measured phase costs to quality. Read only unless --output-dir is given."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiment import job_attempt, read_json, run_root


def read_record(path, time_key, status):
    data = read_json(path)
    if data["status"] != status:
        raise ValueError(f"Unexpected phase status in {path}")
    for key in (time_key, "peak_allocated_memory_mib"):
        value = data[key]
        if value is None and key == "peak_allocated_memory_mib" and data["device"] == "cpu":
            continue
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {key} in {path}")
    return data


def collect(root):
    rows = []
    for folder in sorted(root.glob("exp*/**/training")):
        if not folder.is_dir() or any(p.startswith(".") for p in folder.relative_to(root).parts):
            continue
        run = folder.parent
        relative = run.relative_to(root)
        experiment = relative.parts[0]
        method = run.parent.name if experiment == "exp6_method_comparison" else "lora"
        testing = experiment in ("exp5_final_eval", "exp6_method_comparison")
        completed = folder / "cost.json"
        pruned = folder / "pruned_cost.json"
        evaluation = run / "evaluation" / "cost.json"
        if completed.exists() and pruned.exists():
            raise ValueError(f"Ambiguous costs in {folder}")
        train = {}
        test = {}
        status = "missing_training"
        if pruned.exists():
            status = "pruned"
            train = read_record(pruned, "training_wall_seconds", status)
        elif completed.exists():
            status = "completed"
            train = read_record(completed, "training_wall_seconds", status)
            if testing:
                if evaluation.exists():
                    test = read_record(evaluation, "evaluation_wall_seconds", "completed")
                    if test["seed"] != train["seed"] or test["gpu_name"] != train["gpu_name"]:
                        raise ValueError(f"Mismatched training and evaluation in {run}")
                else:
                    status = "missing_evaluation"
        # A phase can finish before the experiment saves its metrics.
        result_file = {
            "exp3_optuna_stage1": "result.json",
            "exp5_final_eval": "results.json",
        }.get(experiment, "metrics.json")
        if status == "completed" and not (run / result_file).is_file():
            status = "missing_result"
        # Count time spent on interrupted attempts, but never score them as new seeds.
        if testing and job_attempt(run)[1].exists():
            status = "retried"
        rows.append({
            "experiment": experiment, "method": method, "run": relative.as_posix(),
            "status": status, **{k: train.get(k) for k in (
                "seed", "train_samples", "validation_samples", "r", "alpha", "dropout",
                "device", "gpu_name", "trainable_parameters", "total_parameters",
                "steps", "final_export", "training_wall_seconds", "train_validation_seconds",
                "val_bleu", "val_chrf", "val_chrf_pp")},
            "training_peak_mib": train.get("peak_allocated_memory_mib"),
            "evaluation_peak_mib": test.get("peak_allocated_memory_mib"),
            **{k: test.get(k) for k in ("evaluation_wall_seconds", "sample_count",
                                       "use_comet", "test_bleu", "test_chrf", "test_chrf_pp", "test_comet")},
        })
    if not rows:
        raise ValueError(f"No training directories in {root}")
    return rows


def measured_total(group, key):
    """Keep missing phase times distinct from a measured zero."""
    times = [row[key] for row in group if row[key] is not None]
    return sum(times) if times else None


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["experiment"], row["method"], row["device"], row["gpu_name"])
        groups[key].append(row)
    summaries = []
    for (experiment, method, device, gpu), group in groups.items():
        train_peaks = [r["training_peak_mib"] for r in group if r["training_peak_mib"] is not None]
        eval_peaks = [r["evaluation_peak_mib"] for r in group if r["evaluation_peak_mib"] is not None]
        summaries.append({
            "experiment": experiment, "method": method, "device": device, "gpu_name": gpu,
            "completed": sum(r["status"] == "completed" for r in group),
            "pruned": sum(r["status"] == "pruned" for r in group),
            "incomplete": sum(r["status"] not in ("completed", "pruned") for r in group),
            "measured_training_seconds": measured_total(group, "training_wall_seconds"),
            "pruned_seconds_included": sum(r["training_wall_seconds"] for r in group if r["status"] == "pruned"),
            "measured_evaluation_seconds": measured_total(group, "evaluation_wall_seconds"),
            "training_peak_mib": max(train_peaks, default=None),
            "evaluation_peak_mib": max(eval_peaks, default=None),
        })
    return summaries


def comparison(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["experiment"] == "exp6_method_comparison" and row["status"] == "completed":
            groups[row["method"], row["train_samples"], row["device"], row["gpu_name"]].append(row)
    for (method, size, device, gpu), group in sorted(groups.items(), key=lambda item: str(item[0])):
        chrf_pp = [row.get("test_chrf_pp") for row in group]
        yield {
            "method": method, "train_samples": size, "device": device, "gpu_name": gpu,
            "seeds": sorted(r["seed"] for r in group),
            **{f"mean_{key}": mean(r[key] for r in group) for key in (
                "trainable_parameters", "train_validation_seconds", "evaluation_wall_seconds",
                "test_bleu", "test_chrf")},
            "mean_test_chrf_pp": mean(chrf_pp) if None not in chrf_pp else None,
            "training_peak_mib": max((r["training_peak_mib"] for r in group
                                      if r["training_peak_mib"] is not None), default=None),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New directory for CSV tables")
    args = parser.parse_args()
    rows = collect(args.run_dir or run_root())
    totals = summarize(rows)
    print("Observed phases only. Missing jobs are not estimated.")
    print(json.dumps(totals, indent=2, allow_nan=False))
    if args.output_dir:
        tables = {"quality_cost": rows, "cost_summary": totals, "lora_vs_ft": list(comparison(rows))}
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, records in tables.items():
            if records:
                with (args.output_dir / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)


if __name__ == "__main__":
    main()
