"""PEFT E: Summarize one backbone's configurations across seeds.

Input:
    Completed result.json files from one run or the read-only archive.
Output:
    Per-seed scores, configuration statistics and grid effects as CSV.
    Paired reports separate validation winners from their frozen baselines.
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.peft.d_eval_comet import check_prediction, saved_scores
from experiments.peft.peft_config import (
    ALL_METHODS, BACKBONES, BASELINES, GRID, PRIMARY_METRICS, ROOT,
    diagnostic_jobs, read_config, report_options, report_paths, selected_backbones, study_paths,
)
from scripts.evaluation.base_evaluator import check_bleu
from scripts.evaluation.terminology_metrics import domain_scores, load_term_pairs
from scripts.experiment import check_run_dirs, read_json, require_complete


def flatten_record(record: dict, *, baseline=False) -> dict:
    """Keep the original column order for grid jobs and anchor baselines."""
    if baseline:
        row = {
            "method": record.get("method") or record["baseline"],
            "config_id": record.get("config_id") or record["baseline"],
            "seed": record["seed"],
            "train_size": record.get("train_size", 0),
            "training_time_seconds": record.get("training_time_seconds", 0.0),
        }
    else:
        columns = (
            "method", "config_id", "capacity_level", "capacity_axis", "capacity_value",
            "magnitude_level", "magnitude_axis", "magnitude_proxy_type", "magnitude_value",
            "seed", "train_size", "training_time_seconds",
        )
        optional = {"capacity_axis", "capacity_value", "magnitude_axis", "magnitude_proxy_type", "magnitude_value"}
        row = {key: record.get(key) if key in optional else record[key] for key in columns}
    validation = record.get("validation") or {}
    if not baseline or (row["method"] == "full_ft" and "chrf_pp" in validation):
        for key in ("bleu", "chrf", "loss"):
            row[f"validation_{key}"] = validation[key]
        if "chrf_pp" in validation:
            row["validation_chrf_pp"] = validation["chrf_pp"]
    if "backbone" in record:
        row.update(backbone=record["backbone"], model_name=record["model_name"])

    row.update(record.get("parameter_counts", {}))
    for test, metrics in record["tests"].items():
        row.update({f"{test}_{key}": value for key, value in metrics.items()})
    return row


COST_FIELDS = ("train_validation_seconds", "peak_allocated_memory_mib", "trainable_parameters",
               "total_parameters", "trainable_percent", "steps")


def training_cost(folder, row, strict):
    """Keep the original end-to-end timer separate from measured training and validation."""
    path = folder / "training" / "cost.json"
    if row["method"] == "zero_shot":
        return
    if not path.is_file():
        if strict:
            raise FileNotFoundError(path)
        row["train_validation_seconds"] = None
        row["peak_allocated_memory_mib"] = None
        return

    cost = read_json(path)
    if (cost["status"] != "completed" or cost["seed"] != row["seed"]
            or cost["train_samples"] != row["train_size"]
            or cost["trainable_parameters"] > cost["total_parameters"]):
        raise ValueError(f"Unmatched training cost: {path}")
    for key in ("train_validation_seconds", "peak_allocated_memory_mib", "trainable_parameters",
                "total_parameters", "steps"):
        value = cost[key]
        if key == "peak_allocated_memory_mib" and value is None and not strict:
            row[key] = None
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key}: {path}")
        if key in row and row[key] != value:
            raise ValueError(f"Conflicting {key}: {path}")
        row[key] = value
    row["trainable_percent"] = 100 * row["trainable_parameters"] / row["total_parameters"]
    row["device"] = cost.get("gpu_name") or cost["device"]


def input_hashes(cfg):
    """Hash each file once, not once per worker."""
    data = ROOT / cfg["paths"]["data_dir"]
    files = {**cfg["data"], **cfg["evaluation"]}
    return {key: hashlib.sha256((data / files[key]).read_bytes()).hexdigest()
            for key in ("train", "val", "test", "equinor", "glossary")}


def data_version(hashes):
    return hashlib.sha256("".join(hashes.values()).encode()).hexdigest()


def check_backbones(tables, cfg):
    """Pair only verified LoRA grids, never a mixture of archives and new runs."""
    version = data_version(input_hashes(cfg))
    for name, table in tables.items():
        grid = table.loc[table.method == "lora"]
        model = BACKBONES[name]
        if grid.empty or "data_version" not in grid or not grid.data_version.eq(version).all():
            raise ValueError(f"{name}: missing LoRA grid or unverified input data")
        if not grid.validation_reference.eq(cfg["validation_reference"]).all():
            raise ValueError(f"{name}: validation reference mismatch")
        if not grid.model_name.eq(cfg[model.config_key]["pretrained"]).all():
            raise ValueError(f"{name}: unexpected checkpoint")
        if not grid.backbone.eq(model.label).all():
            raise ValueError(f"{name}: wrong backbone")
    combined = pd.concat(tables.values(), ignore_index=True)
    if combined.train_size.nunique(dropna=False) != 1 or combined.scoring.nunique(dropna=False) != 1:
        raise ValueError("Backbones must share the training size and scoring protocol")


def check_record(record, model, cfg, hashes, path):
    """Older archives lack fingerprints. Never infer them from current files."""
    metadata = record.get("metadata", {})
    expected = cfg[model.config_key]
    if record.get("backbone", "nllb_600m") != model.label:
        raise ValueError(f"Unexpected backbone: {path}")
    if "model_name" in record and record["model_name"] != expected["pretrained"]:
        raise ValueError(f"Wrong checkpoint: {path}")
    if not hashes:
        return
    if metadata.get("model") != {**cfg["model"], **expected}:
        raise ValueError(f"Model or language settings changed: {path}")
    frozen = record.get("baseline") == "zero_shot"
    if not frozen and metadata["settings"]["validation_reference"] != cfg["validation_reference"]:
        raise ValueError(f"Validation protocol changed: {path}")
    for key, digest in hashes.items():
        if frozen and key in ("train", "val"):
            continue
        if metadata["data"][key]["sha256"] != digest:
            raise ValueError(f"Different {key} data: {path}")


def rescore_domain(record, folder, terms, scoring):
    """Recompute terminology and number scores only, leaving saved metrics untouched."""
    for test, scores in record["tests"].items():
        predictions = read_json(folder / f"{test}_predictions.json")
        if not predictions:
            raise ValueError(f"No {test} translations in {folder}")
        sources = [item["source"] for item in predictions]
        texts = [item["prediction"] for item in predictions]
        scores.update(domain_scores(sources, texts, terms, scoring=scoring))


def merge_comet(row, folder, comet):
    """Use Step D scores only when the prediction file still matches."""
    for test in ("npd", "equinor"):
        key = row["method"], row["config_id"], row["seed"], test
        score = comet.get(key)
        if score:
            check_prediction(folder / f"{test}_predictions.json", score)
            for field in ("comet", "comet_std", "comet_status"):
                row[f"{test}_{field}"] = score[field]
        elif row.get(f"{test}_comet_status") not in (None, "ok"):
            row[f"{test}_comet"] = None


def collect_results(output_root: Path, *, baseline=False, scoring="legacy", glossary=None,
                    paired=False, strict=False, model=None, cfg=None, hashes=None, comet=None) -> pd.DataFrame:
    """Baselines have no config subfolder and are optional."""
    pattern = "*/seed_*/result.json" if baseline else "*/*/seed_*/result.json"
    rows = []
    terms = None
    for path in output_root.glob(pattern):
        # Step 1: Verify the run and rescore only if the glossary protocol changed.
        record = read_json(path)
        if model:
            check_record(record, model, cfg, hashes, path)
        metadata = record.get("metadata", {})
        if scoring != metadata.get("scoring", "legacy"):
            if terms is None:
                terms = load_term_pairs(glossary)
            rescore_domain(record, path.parent, terms, scoring)

        # Step 2: Add paired analysis fields without changing the legacy layout.
        row = flatten_record(record, baseline=baseline)
        if paired:
            merge_comet(row, path.parent, comet or {})
            if hashes:
                row["data_version"] = data_version(hashes)
                row.update(backbone=model.label, model_name=cfg[model.config_key]["pretrained"])
            if row["method"] == "lora":
                params = record["parameters"]
                row["alpha_over_r"] = params["alpha"] / params["r"]

        # Step 3: Match the job directory and cost to this seed before pooling.
        if paired or strict:
            if path.with_name("failed.json").exists():
                raise ValueError(f"Conflicting failed and completed records: {path}")
            expected = output_root / row["method"]
            if not baseline:
                expected /= row["config_id"]
            if path.parent != expected / f"seed_{row['seed']}":
                raise ValueError(f"Job does not match directory: {path}")
            if not baseline:
                row["parameters"] = record["parameters"]
            training_cost(path.parent, row, strict)
        row["scoring"] = scoring
        if not baseline:
            row["validation_reference"] = metadata.get("settings", {}).get("validation_reference", "decoded")
        rows.append(row)
    if not rows:
        if baseline:
            return pd.DataFrame()
        raise FileNotFoundError(f"No result.json files found under {output_root}")
    return pd.DataFrame(rows).sort_values(["method", "config_id", "seed"])


def summarize_by_config(df: pd.DataFrame, *, baseline=False) -> pd.DataFrame:
    """Average each configuration or baseline over its own seeds."""
    keys = [
        "method", "config_id", "capacity_axis", "capacity_level", "capacity_value",
        "magnitude_axis", "magnitude_proxy_type", "magnitude_level", "magnitude_value",
    ]
    if baseline:
        keys = ["method"]
    elif "backbone" in df:
        keys.insert(0, "backbone")

    measured = "train_validation_seconds" in df or baseline
    metrics = [col for col in df if col.startswith(("npd_", "equinor_")) and not col.endswith("_status")
               and not (measured and col.endswith("_comet_std"))]
    extra = ["validation_bleu", "validation_chrf", "validation_chrf_pp", "training_time_seconds",
             "trainable_parameters", "trainable_percent"]
    if measured:
        extra.extend(["train_validation_seconds", "peak_allocated_memory_mib", "total_parameters", "steps"])
    metrics.extend(col for col in extra if col in df)

    # Keep full precision until after selection, even for near ties.
    groups = df.groupby(keys, dropna=False)
    summary = groups[metrics].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    if measured:
        # Never pass off one available measurement as a three-seed cost.
        summary["n_seeds"] = groups.size()
        if "alpha_over_r" in df:
            summary["alpha_over_r"] = groups["alpha_over_r"].first()
        for key in ("npd_comet", "equinor_comet"):
            if key in df:
                count = groups[key].count()
                summary[f"{key}_n"] = count
                summary.loc[count != groups.size(), [f"{key}_mean", f"{key}_std"]] = float("nan")
        for key in COST_FIELDS:
            if key in df:
                missing = groups[key].count() != groups.size()
                summary.loc[missing, [f"{key}_mean", f"{key}_std"]] = float("nan")
        if "device" in df:
            summary["device"] = groups["device"].first()
    return summary.reset_index()


def best_configs(config_summary: pd.DataFrame) -> pd.DataFrame:
    """Choose by validation BLEU only. Break exact ties by configuration ID."""
    ranked = config_summary.sort_values(
        ["method", "validation_bleu_mean", "config_id"], ascending=[True, False, True]
    )
    return ranked.drop_duplicates("method").reset_index(drop=True)


def factorial_effects(ll, lh, hl, hh):
    """First letter: capacity. Second: alpha (LoRA) or learning rate."""
    capacity = ((hl - ll) + (hh - lh)) / 2
    magnitude = ((lh - ll) + (hh - hl)) / 2
    return {
        "capacity_effect": capacity,
        "magnitude_effect": magnitude,
        "signed_gap": magnitude - capacity,
        "dominance_gap": abs(magnitude) - abs(capacity),
        "interaction": (hh - hl) - (lh - ll),
    }


def mean_effect(group: pd.DataFrame, metric: str) -> dict:
    """Use the same signed high-minus-low contrasts in the report and bootstrap."""
    def contrast(axis):
        high = group.loc[group[axis] == "high", metric].mean()
        low = group.loc[group[axis] == "low", metric].mean()
        return high - low

    capacity = contrast("capacity_level")
    magnitude = contrast("magnitude_level")
    return {
        "capacity_effect": capacity,
        "magnitude_effect": magnitude,
        "dominance_gap": magnitude - capacity,
    }


def dominant_axis(effects: dict) -> str:
    """Compare absolute effect sizes, not the sign of the gap."""
    capacity = abs(effects["capacity_effect"])
    magnitude = abs(effects["magnitude_effect"])
    if capacity > magnitude:
        return "capacity"
    if magnitude > capacity:
        return "magnitude"
    return "tie"


def corner_groups(df):
    levels = ["low", "high"]
    corners = df["capacity_level"].isin(levels) & df["magnitude_level"].isin(levels)
    return df.loc[corners].groupby("method")


def effect_table(df: pd.DataFrame, *, paired=False) -> pd.DataFrame:
    rows = []
    for method, group in corner_groups(df):
        for test_name in ("npd", "equinor"):
            for metric in (*PRIMARY_METRICS, "chrf_pp"):
                col = f"{test_name}_{metric}"
                if col not in group.columns:
                    continue
                row = {
                    "method": method,
                    "test": test_name,
                    "metric": metric,
                    "capacity_axis": group["capacity_axis"].iloc[0],
                    "magnitude_axis": group["magnitude_axis"].iloc[0],
                    "magnitude_proxy_type": group["magnitude_proxy_type"].iloc[0],
                }
                if "backbone" in group:
                    row["backbone"] = group["backbone"].iloc[0]
                if paired:
                    cells = group.groupby(["capacity_level", "magnitude_level"])[col].mean()
                    row.update(factorial_effects(cells["low", "low"], cells["low", "high"],
                                                 cells["high", "low"], cells["high", "high"]))
                else:
                    row.update(mean_effect(group, col))
                row["dominant_axis"] = dominant_axis(row)
                rows.append(row)
    return pd.DataFrame(rows).round(6)


def check_test_scores(df):
    """Old reports lack chrF++. If present, require both test sets and every seed."""
    metrics = PRIMARY_METRICS
    if "npd_chrf_pp" in df or "equinor_chrf_pp" in df:
        metrics = (*metrics, "chrf_pp")
    for test in ("npd", "equinor"):
        for metric in metrics:
            key = f"{test}_{metric}"
            upper = 100 if metric in ("chrf", "chrf_pp") else 1
            if key not in df or not all(type(x) in (int, float) and 0 <= x <= upper for x in df[key]):
                raise ValueError(f"Missing or invalid {key}")


def check_grid(df, seeds, *, grids=None, required=None, paired=False):
    """Report absent methods separately, but never average a partial method."""
    for column in ("scoring", "validation_reference", "model_name", "backbone", "data_version"):
        if column in df and df[column].nunique(dropna=False) != 1:
            raise ValueError(f"Cannot combine different {column} protocols")
    for score in df["validation_bleu"]:
        check_bleu(score)
    if "validation_chrf_pp" in df and not df.validation_chrf_pp.between(0, 100).all():
        raise ValueError("Missing or invalid validation chrF++")
    methods = required if required is not None else df["method"].unique()
    expected = diagnostic_jobs(seeds, methods, grids=grids)
    require_complete(
        zip(df["method"], df["config_id"], df["seed"]),
        [(job["method"], job["config_id"], job["seed"]) for job in expected],
    )
    # Labels also define the grouping keys. A typo must not split a three-seed mean.
    by_id = {(job["method"], job["config_id"], job["seed"]): job for job in expected}
    for row in df.to_dict("records"):
        job = by_id[row["method"], row["config_id"], row["seed"]]
        if isinstance(row.get("parameters"), dict) and row["parameters"] != job["parameters"]:
            raise ValueError(f"Parameters changed for {row['config_id']}")
        for key in ("capacity_axis", "capacity_value", "capacity_level", "magnitude_axis",
                    "magnitude_value", "magnitude_level", "magnitude_proxy_type"):
            if row.get(key) != job[key]:
                raise ValueError(f"Inconsistent {key} for {row['config_id']}")
    if paired or required is not None:
        check_test_scores(df)
        if "validation_chrf" not in df or not df.validation_chrf.between(0, 100).all():
            raise ValueError("Missing or invalid validation chrF")
        if df["train_size"].nunique(dropna=False) != 1 or df["train_size"].isna().any():
            raise ValueError("Inconsistent training sizes")


def check_baselines(df, seeds, size, strict, *, nllb=True):
    """Zero-shot needs one result. Full FT must pair with every training seed."""
    if df.empty:
        if strict:
            raise ValueError("Missing required baselines")
        return
    check_test_scores(df)
    zero = df.loc[df.method == "zero_shot"]
    full = df.loc[df.method == "full_ft"]
    if len(full) + len(zero) != len(df) or (not nllb and not full.empty):
        raise ValueError("Unexpected baseline for this backbone")
    if strict or not zero.empty:
        if len(zero) != 1 or zero.seed.iloc[0] != seeds[0] or zero.train_size.iloc[0] != 0:
            raise ValueError("Expected one frozen zero-shot run at the first seed")
    if nllb and (strict or not full.empty):
        require_complete(full.seed, seeds)
        if not full.train_size.eq(size).all():
            raise ValueError("Full FT must use the same training size as PEFT")


def study_tables(df, baselines, paired):
    """Summarize paired training costs separately from the end-to-end timer."""
    devices = {d for table in (df, baselines) if table is not None
               for d in table.get("device", []) if pd.notna(d)}
    if len(devices) > 1:
        raise ValueError(f"Do not pool costs across devices: {sorted(devices)}")
    summary = summarize_by_config(df)
    tables = {"results": df, "summary_by_config": summary.round(6),
              "capacity_magnitude_effects": effect_table(df, paired=paired)}
    if baselines is None and not paired:
        return tables

    # Select before rounding. A frozen baseline has no training-seed variance.
    winners = best_configs(summary)
    if baselines is not None and not baselines.empty:
        tables["anchor_baselines"] = baselines
        if paired:
            tables["baseline_summary"] = summarize_by_config(baselines, baseline=True).round(6)
            zero = baselines.loc[baselines.method == "zero_shot"]
            if not zero.empty:
                add_gains(winners, zero.iloc[0])
    tables["best_configs"] = winners.round(6)
    return tables


def add_gains(winners, zero):
    """Compare each validation winner only to its own frozen checkpoint."""
    for test in ("npd", "equinor"):
        for metric in (*PRIMARY_METRICS, "chrf_pp", "comet"):
            key = f"{test}_{metric}"
            if key in zero and pd.notna(zero[key]) and f"{key}_mean" in winners:
                winners[f"{key}_gain"] = winners[f"{key}_mean"] - zero[key]


def summarize_backbone(name, cfg, args, source, reports, scoring, hashes):
    # Step 1: Keep the original NLLB method grid separate from LoRA-only checks.
    model = BACKBONES[name]
    folder = model.folder
    seeds = cfg["experiment"]["seeds"]
    paired = args.statistics == "paired"
    comet = saved_scores(study_paths(cfg, args.archive)[1], folder, seeds) if paired else {}
    options = dict(scoring=scoring, paired=paired, strict=args.strict, model=model, cfg=cfg,
                   glossary=ROOT / cfg["paths"]["data_dir"] / cfg["evaluation"]["glossary"],
                   hashes=hashes, comet=comet)
    df = collect_results(source / folder, **options)
    required = ("lora",) if folder != GRID else (ALL_METHODS if args.strict else None)
    check_grid(df, seeds, grids=cfg["methods"], required=required, paired=paired)
    size = cfg["experiment"]["train_size"]
    if args.strict and size != "full" and not df.train_size.eq(size).all():
        raise ValueError("Training size differs from the study configuration")

    # Step 2: Never pool frozen models with the four LoRA configurations.
    base = BASELINES if folder == GRID else folder
    baselines = collect_results(source / base, baseline=True, **options)
    if paired or args.strict:
        check_baselines(baselines, seeds, df.train_size.iloc[0], args.strict, nllb=folder == GRID)
    if folder != GRID and not paired and baselines.empty:
        baselines = None  # Preserve the three original M2M100 archive tables.
    tables = study_tables(df.drop(columns="parameters", errors="ignore"), baselines, paired)
    return {reports / folder / f"{key}.csv": table for key, table in tables.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-metric", choices=["validation_bleu"], help=argparse.SUPPRESS)
    return report_options(parser)


def main():
    # Step 1: Select the runs and scoring protocol.
    args = parse_args()
    cfg = read_config()
    source, reports, scoring = report_paths(cfg, args.archive, args.scoring, args.statistics, args.report_version)

    # Step 2: Check new runs against the same input files. Archives lack hashes.
    hashes = None if args.archive else input_hashes(cfg)

    tables = {}
    for name in selected_backbones(args.backbone):
        tables.update(summarize_backbone(name, cfg, args, source, reports, scoring, hashes))

    # Step 3: Never replace the inputs of an existing Bootstrap analysis.
    check_run_dirs(tables)
    for path, table in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, mode="x", index=False)
        print(f"Saved {len(table)} rows to {path}")


if __name__ == "__main__":
    main()
