"""Plot measured study costs or the archived job durations, never mixed."""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCALING = "exp1_data_scaling"
COMPARISON = "exp6_method_comparison"
BLUE, ORANGE, INK = "#176690", "#BD5028", "#203643"


def archived_scaling(root):
    """Match the original four-line Slurm logs to their exact validation metrics."""
    rows = []
    for path in sorted((root / "job_logs").glob("job_*.log")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) != 4:
            raise ValueError(f"Ambiguous or incomplete job: {path}")
        start = re.fullmatch(r"(\S+)\s+job_id=(\d+) size=(\d+) seed=(\d+) total_jobs=(\d+)", lines[0])
        end = re.fullmatch(r"(\S+)\s+Done\.", lines[-1])
        if not start or not end:
            raise ValueError(f"Ambiguous or incomplete job: {path}")
        _, job, size, seed, expected = start.groups()
        metrics = root / f"size_{size}" / f"seed_{seed}" / "metrics.json"
        row = json.loads(metrics.read_text(encoding="utf-8"))
        if (row["data_size"], row["seed"]) != (int(size), int(seed)) or row.get("failed"):
            raise ValueError(f"Mismatched job: {metrics}")
        if f"val BLEU={row['val_bleu']:.4f}" not in lines[1]:
            raise ValueError(f"Validation BLEU differs: {path}")
        # Historical array jobs have a four-hour limit and may span midnight.
        duration = (datetime.strptime(end[1], "%H:%M:%S") - datetime.strptime(start[1], "%H:%M:%S")).seconds
        if not 0 < duration <= 4 * 3600:
            raise ValueError(f"Invalid timestamps: {path}")
        rows.append(dict(job=int(job), expected=int(expected), train_samples=int(size),
                         seed=int(seed), val_bleu=row["val_bleu"], seconds=duration))
    if not rows or sorted(r["job"] for r in rows) != list(range(len(rows))) or any(
        r["expected"] != len(rows) for r in rows
    ):
        raise ValueError(f"Incomplete archived job array in {root}")
    return pd.DataFrame(rows)


def datasets(args):
    if args.archive_root:
        first = archived_scaling(args.archive_root / SCALING / "raw_runs")
        sixth = pd.read_csv(args.archive_root / COMPARISON / "comparison_results.csv")
        sixth = sixth.rename(columns={"data_size": "train_samples", "training_time_seconds": "seconds"})
        return first, sixth
    data = pd.read_csv(args.quality_cost)
    data = data[data.experiment.isin([SCALING, COMPARISON]) & data.status.ne("retried")].copy()
    if data.empty or not data.status.eq("completed").all():
        raise ValueError("Expected complete measurements for experiment 1 or 6")
    data["seconds"] = data["train_validation_seconds"]
    return data[data.experiment == SCALING], data[data.experiment == COMPARISON]


def validate(df, comparison=False):
    if df.empty:
        return
    if "device" in df and len(df[["device", "gpu_name"]].drop_duplicates()) != 1:
        raise ValueError("Separate different devices before plotting")
    scores = ["test_bleu", "test_chrf"] if comparison else ["val_bleu"]
    if not np.isfinite(df[["seed", "train_samples", "seconds", *scores]]).all().all():
        raise ValueError("Missing or non-finite observations")
    if (df.seconds <= 0).any() or (df.train_samples <= 0).any() or not df[scores[0]].between(0, 1).all():
        raise ValueError("Invalid training size, time or BLEU scale")
    if comparison and set(df.method) != {"lora", "ft"}:
        raise ValueError("Both LoRA and FT are required")
    keys = ["train_samples"] + (["method"] if comparison else [])
    expected = df.train_samples.nunique() * df.seed.nunique() * (2 if comparison else 1)
    if df.duplicated(keys + ["seed"]).any() or len(df) != expected:
        raise ValueError("Every size and method must have the same distinct seeds")


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#BDCBD0")
    ax.grid(axis="y", color="#DFE7E9", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7, colors=INK)


def plot_scaling(df, archived):
    summary = df.groupby("train_samples").agg(seconds=("seconds", "mean"),
                                              bleu=("val_bleu", "mean"), sd=("val_bleu", "std"))
    fig, ax = plt.subplots(figsize=(10, 5.7), layout="constrained")
    style(ax)
    x, y = summary.seconds / 60, summary.bleu * 100
    ax.errorbar(x, y, yerr=summary.sd.fillna(0) * 100, color=BLUE, marker="o",
                markersize=6, linewidth=1.8, capsize=3)
    for i, size in enumerate(summary.index):
        highlight = size == 8000
        if highlight:
            ax.scatter(x.iloc[i], y.iloc[i], s=85, color=ORANGE, zorder=4)
        ax.annotate(f"{size:,}", (x.iloc[i], y.iloc[i]), xytext=(9, -15 if i % 2 else 9),
                    textcoords="offset points", color=ORANGE if highlight else INK,
                    fontweight="bold" if highlight else "normal")
    ax.margins(x=.12, y=.16)
    ax.set_xlabel("Job elapsed time including test evaluation (min)" if archived
                  else "Training and validation time before final export (min)", labelpad=10)
    ax.set_ylabel("Validation BLEU (0-100)", labelpad=9)
    ax.set_title("Data scaling: translation quality and time", loc="left", color=INK,
                 fontweight="bold", fontsize=16, pad=30)
    ax.text(0, 1.035, f"Labels: training pairs    /    Mean and SD across {df.seed.nunique()} seeds",
            transform=ax.transAxes, color=INK)
    return fig


def plot_comparison(df, archived):
    panels = [("test_bleu", "Test BLEU (0-100)", 100),
              ("seconds", "Recorded training time (min)" if archived else "Training + validation (min)", 1/60)]
    for key, title, scale in [("training_peak_mib", "Peak GPU memory (MiB)", 1),
                              ("trainable_parameters", "Trainable parameters (millions)", 1e-6)]:
        if key in df and np.isfinite(df[key]).all() and (df[key] > 0).all():
            panels.append((key, title, scale))
    if "test_chrf_pp" in df and df.test_chrf_pp.notna().all():
        panels[1:1] = [("test_chrf", "Test chrF", 1), ("test_chrf_pp", "Test chrF++", 1)]
    elif len(panels) == 2:
        panels.insert(1, ("test_chrf", "Test chrF", 1))
    cols = 2 if len(panels) == 4 else 3
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 8 if rows == 2 else 4.8),
                             layout="constrained")
    for unused in axes.flat[len(panels):]:
        unused.remove()
    sizes = sorted(df.train_samples.unique())
    for ax, (key, title, scale) in zip(axes.flat, panels):
        style(ax)
        for method, name, color, marker in [("lora", "LoRA", BLUE, "o"), ("ft", "Full FT", ORANGE, "s")]:
            groups = df[df.method == method].groupby("train_samples")[key]
            values = groups.max() if key == "training_peak_mib" else groups.mean()
            ax.plot(range(len(sizes)), values * scale, color=color, marker=marker,
                    linewidth=2, markersize=5, label=name)
        ax.set_xticks(range(len(sizes)), [f"{s:,}" for s in sizes], rotation=30, ha="right")
        ax.set_xlabel("Training pairs", labelpad=8)
        ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=10)
        ax.margins(y=.16)
    axes.flat[0].legend(frameon=False, loc="best")
    fig.suptitle(f"LoRA vs full fine-tuning    /    {df.seed.nunique()} matched seeds",
                 fontsize=16, fontweight="bold", color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--quality-cost", type=Path, help="quality_cost.csv from 06_quality_cost.py")
    source.add_argument("--archive-root", type=Path, help="Original outputs directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New figure directory")
    args = parser.parse_args()
    first, sixth = datasets(args)
    validate(first)
    validate(sixth, comparison=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for data, plot, name in [(first, plot_scaling, "exp1_quality_cost"),
                             (sixth, plot_comparison, "exp6_lora_vs_ft_efficiency")]:
        if not data.empty:
            fig = plot(data, args.archive_root is not None)
            path = args.output_dir / f"{name}.png"
            fig.savefig(path, dpi=240, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved {path} ({len(data)} observations)")


if __name__ == "__main__":
    main()
