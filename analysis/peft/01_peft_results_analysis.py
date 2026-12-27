"""PEFT analysis: Report variation over the entire grid.

Input:
    Step E results.csv, with one row per configuration and seed.
Output:
    Pooled grid variation, validation winners and cost by backbone.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.e_summary import COST_FIELDS, check_backbones
from experiments.peft.f_bootstrap import load_results
from experiments.peft.peft_config import (
    BACKBONES, PRIMARY_METRICS, read_config, report_options, report_paths, selected_backbones,
)
from scripts.experiment import check_run_dirs


def pooled_grid(df, paired):
    """Variation across settings and seeds, not uncertainty for one winner."""
    columns = [key for key in ("validation_bleu", "validation_chrf", "validation_chrf_pp") if key in df]
    for test in ("npd", "equinor"):
        columns.extend(f"{test}_{metric}" for metric in PRIMARY_METRICS)
        if f"{test}_chrf_pp" in df:
            columns.append(f"{test}_chrf_pp")
        if paired and f"{test}_comet" in df:
            columns.append(f"{test}_comet")
    columns.append("training_time_seconds")
    if paired:
        columns.extend(key for key in COST_FIELDS if key in df)

    groups = df.groupby("method")
    table = groups[columns].agg(["mean", "std"]).round(4)
    if paired:
        for key in (*COST_FIELDS, "npd_comet", "equinor_comet"):
            if key in df:
                count = groups[key].count()
                table.loc[count != groups.size(), key] = float("nan")
                if key.endswith("_comet"):
                    table[key, "n"] = count
    return table


def main():
    # Step 1: Verify the Step E winners against unrounded validation scores.
    args = report_options(argparse.ArgumentParser(description=__doc__))
    cfg = read_config()
    _, reports, scoring = report_paths(cfg, args.archive, args.scoring, args.statistics, args.report_version)
    paired = args.statistics == "paired"
    studies, winners = {}, []
    for name in selected_backbones(args.backbone):
        folder = reports / BACKBONES[name].folder
        df, _ = load_results(folder, cfg["experiment"]["seeds"], scoring, grids=cfg["methods"],
                             paired=paired, strict=args.strict)
        studies[name] = df
        if args.backbone == "all":
            selected = pd.read_csv(folder / "best_configs.csv")
            selected["backbone"] = name
            winners.append(selected)
    if len(studies) > 1:
        check_backbones(studies, cfg)

    # Step 2: Separate pooled sensitivity from the selected configuration's seed variation.
    output = reports / "joint" if len(studies) > 1 else reports
    tables = {output / BACKBONES[name].folder / "paper_table_summary.csv": pooled_grid(df, paired)
              for name, df in studies.items()}

    # Step 3: Compare LoRA winners, not pooled methods or unmatched costs.
    if len(studies) > 1:
        best = pd.concat(winners, ignore_index=True)
        lora = best.loc[best.method == "lora"]
        tables[output / "cross_backbone_winners.csv"] = lora
        settings = pd.concat([df.loc[df.method == "lora"].assign(backbone=name)
                              for name, df in studies.items()], ignore_index=True)
        scores = [f"{split}_{metric}" for split in ("validation", "npd", "equinor")
                  for metric in ("bleu", "chrf", "chrf_pp") if f"{split}_{metric}" in settings]
        columns = ["backbone", "config_id", "alpha_over_r", "seed", *scores, "device", *COST_FIELDS]
        tables[output / "cross_backbone_quality_cost.csv"] = settings.reindex(columns=columns)

    # Step 4: Keep paper tables with the exact Step E version used above.
    check_run_dirs(tables)
    for path, table in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, mode="x", index=path.name == "paper_table_summary.csv")
        print(path, table, sep="\n")


if __name__ == "__main__":
    main()
