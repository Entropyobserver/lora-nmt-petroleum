import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation.base_evaluator import check_scores
from scripts.experiment import read_json, run_root

OUTPUTS = run_root()
DEFAULT_RESULTS_FILE = OUTPUTS / "exp1_data_scaling" / "summaries" / "results.json"
DEFAULT_OUTPUT_FILE = OUTPUTS / "figures" / "exp1_data_scaling" / "data_scaling_analysis.png"


def load_and_group(results_file):
    # Step 1: Accept both historical size labels and the current data_size field.
    rows = [row for row in read_json(Path(results_file)) if not row.get("failed")]
    if not rows:
        raise ValueError(f"No valid results found in {results_file}")
    size_field = next((key for key in ("data_size", "actual_size", "sample_size") if key in rows[0]), None)
    if not size_field:
        raise KeyError("Missing training size")

    # Step 2: Plot only validated scores. Single seeds have zero error-bar length.
    metrics = ["val_bleu", "val_chrf"]
    if all("val_chrf_pp" in row for row in rows):
        metrics.append("val_chrf_pp")
    grouped = defaultdict(list)
    for row in rows:
        check_scores(row, "val_")
        grouped[row[size_field]].append([row[key] for key in metrics])

    sizes = sorted(grouped)
    means = [np.mean(grouped[size], axis=0) for size in sizes]
    stds = [np.std(grouped[size], axis=0, ddof=1) if len(grouped[size]) > 1 else np.zeros(len(metrics))
            for size in sizes]
    return sizes, dict(zip(metrics, zip(*means))), dict(zip(metrics, zip(*stds)))


def compute_marginal_gains(sizes, bleus):
    gains = [0]
    for i in range(1, len(sizes)):
        gain = bleus[i] - bleus[i - 1]
        size_diff = sizes[i] - sizes[i - 1]
        gains.append(gain / (size_diff / 1000))
    return gains


def find_optimal(sizes, bleus, threshold=0.95):
    best = max(bleus)
    for i, bleu in enumerate(bleus):
        if bleu >= best * threshold:
            return i, best
    return None, best


def plot_quality(ax, sizes, means, stds, optimal_idx, best_bleu):
    color1 = "#2E86AB"
    color2 = "#A23B72"

    bleus = means["val_bleu"]
    ax.errorbar(sizes, bleus, yerr=stds["val_bleu"], fmt="o-", linewidth=2.5, markersize=8,
                color=color1, capsize=5, capthick=2, label="BLEU")
    ax.set_xlabel("Training Data Size", fontsize=12)
    ax.set_ylabel("BLEU Score", color=color1, fontsize=12)
    ax.tick_params(axis="y", labelcolor=color1)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=best_bleu * 0.95, color="red", linestyle="--", alpha=0.6,
               linewidth=1.5, label="95% BLEU threshold")

    if optimal_idx is not None:
        opt_size = sizes[optimal_idx]
        opt_bleu = bleus[optimal_idx]
        ax.plot(opt_size, opt_bleu, "r*", markersize=20, zorder=5)
        ax.annotate(
            f"First at 95%\n{opt_size} samples\n{opt_bleu/best_bleu*100:.1f}% of max",
            xy=(opt_size, opt_bleu),
            xytext=(opt_size * 0.6, opt_bleu * 0.92),
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.7),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.3", color="red", lw=2),
        )

    ax2 = ax.twinx()
    ax2.errorbar(sizes, means["val_chrf"], yerr=stds["val_chrf"], fmt="s--", linewidth=2.5, markersize=8,
                 color=color2, capsize=5, capthick=2, label="chrF")
    if "val_chrf_pp" in means:
        ax2.errorbar(sizes, means["val_chrf_pp"], yerr=stds["val_chrf_pp"], fmt="^:",
                     color="#168570", linewidth=2, capsize=5, label="chrF++")
    ax2.set_ylabel("chrF / chrF++" if "val_chrf_pp" in means else "chrF Score", color=color2, fontsize=12)
    ax2.tick_params(axis="y", labelcolor=color2)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=10)
    ax.set_title(
        "Translation Quality vs Training Data Size (validation)",
        fontsize=14,
        fontweight="bold",
    )


def plot_marginal(ax, sizes, gains):
    from matplotlib.patches import Patch

    colors = []
    for g in gains:
        if g > 0.05: colors.append("#2E86AB")
        elif g > 0.01: colors.append("#4A9EBD")
        elif g > 0.005: colors.append("#F18F01")
        else: colors.append("#C73E1D")

    ax.bar(range(len(sizes)), gains, color=colors, alpha=0.7, edgecolor="black", linewidth=1.2)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels(sizes, rotation=45, ha="right")
    ax.set_xlabel("Training Data Size", fontsize=12)
    ax.set_ylabel("BLEU Gain per 1,000 Samples", fontsize=12)
    ax.set_title("Marginal Efficiency Analysis", fontsize=14, fontweight="bold")
    ax.axhline(y=0.005, color="red", linestyle="--", alpha=0.6, linewidth=1.5)
    ax.grid(True, alpha=0.3, axis="y")

    legend_elements = [
        Patch(facecolor="#2E86AB", alpha=0.7, edgecolor="black", label="High efficiency (>0.05)"),
        Patch(facecolor="#4A9EBD", alpha=0.7, edgecolor="black", label="Medium efficiency (0.01-0.05)"),
        Patch(facecolor="#F18F01", alpha=0.7, edgecolor="black", label="Low efficiency (0.005-0.01)"),
        Patch(facecolor="#C73E1D", alpha=0.7, edgecolor="black", label="Diminishing returns (<0.005)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS_FILE)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    args = parser.parse_args()

    sizes, means, stds = load_and_group(args.results_file)
    bleus = means["val_bleu"]
    gains = compute_marginal_gains(sizes, bleus)
    optimal_idx, best_bleu = find_optimal(sizes, bleus)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    plot_quality(ax1, sizes, means, stds, optimal_idx, best_bleu)
    plot_marginal(ax2, sizes, gains)

    plt.tight_layout()
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved to {args.output_file}")
    print(f"Best BLEU: {best_bleu:.4f}, 95% threshold: {best_bleu*0.95:.4f}")
    if optimal_idx is not None:
        print(f"First at 95%: {sizes[optimal_idx]} samples ({bleus[optimal_idx]:.4f} BLEU)")


if __name__ == "__main__":
    main()
