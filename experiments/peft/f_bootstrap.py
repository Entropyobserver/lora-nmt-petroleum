"""PEFT F: Estimate uncertainty across seeds and sentences or Equinor documents.

Input:
    Step E results.csv, best_configs.csv and the matching saved translations.
Output:
    Method comparisons, within-grid contrasts and optional paired differences
    in LoRA effects between backbones.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiment import check_run_dirs, read_json
from experiments.peft.d_eval_comet import check_prediction, saved_scores
from experiments.peft.e_summary import (
    best_configs, check_backbones, check_grid, corner_groups, factorial_effects, mean_effect, summarize_by_config,
)
from experiments.peft.peft_config import (
    ALL_METHODS, BACKBONES, DOMAIN_METRICS, GRID, M2M, ROOT, read_config, report_options,
    report_paths, selected_backbones, study_paths,
)
from scripts.evaluation.terminology_metrics import (
    build_target_index,
    load_term_pairs,
    number_preservation,
    pooled_terms,
    term_scores,
    terminology_metrics_single,
)


BOOTSTRAP_METRICS = ("sentence_chrf", "sentence_chrf_pp", *DOMAIN_METRICS)
PAIRED_METRICS = ("chrf", "chrf_pp", *DOMAIN_METRICS)
DEFAULT_DRAWS = 1000
DEFAULT_SEED = 2026


def write_rows(path: Path, rows: List[Dict]):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="x", columns=sorted(df.columns), index=False)


def char_ngrams(text: str, order: int) -> List[str]:
    text = " ".join(text.lower().split())
    if len(text) < order:
        return []
    return [text[index : index + order] for index in range(len(text) - order + 1)]


def sentence_chrf(prediction: str, reference: str, max_order: int = 6, beta: float = 2.0) -> float:
    scores = []
    for order in range(1, max_order + 1):
        pred_ngrams = char_ngrams(prediction, order)
        ref_ngrams = char_ngrams(reference, order)
        if not pred_ngrams or not ref_ngrams:
            scores.append(0.0)
            continue

        common = Counter(pred_ngrams) & Counter(ref_ngrams)
        overlap = sum(common.values())
        precision = overlap / len(pred_ngrams)
        recall = overlap / len(ref_ngrams)
        if precision + recall == 0:
            scores.append(0.0)
            continue

        beta2 = beta * beta
        scores.append((1 + beta2) * precision * recall / (beta2 * precision + recall))

    return 100 * sum(scores) / len(scores)


def load_results(folder: Path, seeds, scoring="legacy", *, grids=None, paired=False, strict=False):
    """Reject stale winners from an earlier test-ranked report."""
    df = pd.read_csv(folder / "results.csv", float_precision="round_trip")
    required = ALL_METHODS if strict else None
    if folder.name in {m.folder for m in BACKBONES.values()} - {GRID}:
        required = ("lora",)
    check_grid(df, seeds, grids=grids, paired=paired, required=required)
    recorded = df["scoring"].iloc[0] if "scoring" in df else "legacy"
    if recorded != scoring:
        raise ValueError(f"Expected {scoring} scores, found {recorded}. Run Step E again.")
    winners = best_configs(summarize_by_config(df))
    path = folder / "best_configs.csv"
    # Historical M2M100 summaries contain only the grid, not a winners table.
    if folder.name == M2M and not paired and not path.exists():
        return df, dict(zip(winners["method"], winners["config_id"]))
    saved = pd.read_csv(path)
    keys = ["method", "config_id"]
    if not winners[keys].equals(saved[keys]):
        raise ValueError("Validation winners changed. Run e_summary.py again.")
    return df, dict(zip(saved["method"], saved["config_id"]))


def check_alignment(rows_a: List[Dict], rows_b: List[Dict], label: str):
    if len(rows_a) != len(rows_b):
        raise ValueError(f"{label}: row count differs ({len(rows_a)} vs {len(rows_b)})")

    for index, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
        if row_a["source"] != row_b["source"] or row_a["reference"] != row_b["reference"]:
            raise ValueError(f"{label}: source/reference mismatch at row {index}")


def prepare_prediction_rows(rows: List[Dict], term_pairs, target_to_sources, scoring) -> List[Dict]:
    from sacrebleu.metrics import CHRF

    chrf_pp = CHRF(word_order=2)
    prepared = []
    for row in rows:
        item = dict(row)
        item["_sentence_chrf"] = sentence_chrf(row["prediction"], row["reference"])
        item["_sentence_chrf_pp"] = chrf_pp.sentence_score(row["prediction"], [row["reference"]]).score
        item["_term_metrics"] = terminology_metrics_single(
            row["source"], row["prediction"], term_pairs, target_to_sources, scoring=scoring
        )
        item["_numbers"] = number_preservation([row["source"]], [row["prediction"]], scoring=scoring)
        prepared.append(item)
    return prepared


def aggregate_rows(rows: List[Dict], indices: np.ndarray | None = None) -> Dict[str, float]:
    selected = rows if indices is None else [rows[int(index)] for index in indices]
    if not selected:
        return {metric: 0.0 for metric in BOOTSTRAP_METRICS}

    sentence_scores = {
        key: float(np.mean([row["_" + key] for row in selected]))
        for key in ("sentence_chrf", "sentence_chrf_pp")
    }
    scores, _ = pooled_terms([row["_term_metrics"] for row in selected])
    numbers_required = sum(row["_numbers"]["numbers_required"] for row in selected)
    numbers_preserved = sum(row["_numbers"]["numbers_preserved"] for row in selected)

    return {
        **sentence_scores,
        **scores,
        "number_preservation": numbers_preserved / numbers_required if numbers_required else 0.0,
    }


def summarize_metric_values(values: List[float]) -> Dict[str, float]:
    return {metric: float(np.mean([item[metric] for item in values])) for metric in BOOTSTRAP_METRICS}


def load_prepared_predictions(output_root, method, config_id, seed, test_name,
                              term_pairs, target_to_sources, scoring):
    path = output_root / method / config_id / f"seed_{seed}" / f"{test_name}_predictions.json"
    rows = read_json(path)
    if not rows:
        raise ValueError(f"Empty prediction file: {path}")
    return prepare_prediction_rows(rows, term_pairs, target_to_sources, scoring)


def hierarchical_method_bootstrap(
    seed_rows_a: Dict[int, List[Dict]],
    seed_rows_b: Dict[int, List[Dict]],
    n_bootstrap: int,
    rng,
) -> List[Dict]:
    seeds = np.array(sorted(set(seed_rows_a) & set(seed_rows_b)))
    observed_a = summarize_metric_values([aggregate_rows(seed_rows_a[int(seed)]) for seed in seeds])
    observed_b = summarize_metric_values([aggregate_rows(seed_rows_b[int(seed)]) for seed in seeds])

    deltas = {metric: [] for metric in BOOTSTRAP_METRICS}
    for _ in range(n_bootstrap):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        sampled_a = []
        sampled_b = []
        for seed in sampled_seeds:
            rows_a = seed_rows_a[int(seed)]
            rows_b = seed_rows_b[int(seed)]
            n_items = len(rows_a)
            indices = rng.integers(0, n_items, size=n_items)
            sampled_a.append(aggregate_rows(rows_a, indices))
            sampled_b.append(aggregate_rows(rows_b, indices))

        metrics_a = summarize_metric_values(sampled_a)
        metrics_b = summarize_metric_values(sampled_b)
        for metric in BOOTSTRAP_METRICS:
            deltas[metric].append(metrics_a[metric] - metrics_b[metric])

    rows = []
    for metric, values in deltas.items():
        observed_delta = observed_a[metric] - observed_b[metric]
        le_zero = sum(value <= 0 for value in values) / len(values)
        ge_zero = sum(value >= 0 for value in values) / len(values)
        p_value = min(1.0, 2 * min(le_zero, ge_zero))
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append(
            {
                "metric": metric,
                "observed_a": observed_a[metric],
                "observed_b": observed_b[metric],
                "observed_delta": observed_delta,
                "bootstrap_mean_delta": float(np.mean(values)),
                "ci_low": float(low),
                "ci_high": float(high),
                "p_value_two_sided": p_value,
                "significant_05": p_value < 0.05,
                "n_seeds": len(seeds),
                "n_bootstrap": n_bootstrap,
            }
        )
    return rows


def method_comparison_tests(winners, best, test_name, n_bootstrap, rng):
    """Compare the same seeds and sentences for each pair of validation winners."""
    rows = []
    for method_a, method_b in combinations(sorted(best), 2):
        a, b = winners[method_a], winners[method_b]
        for seed in sorted(a.keys() & b.keys()):
            check_alignment(a[seed], b[seed], f"{method_a} vs {method_b}, seed={seed}, test={test_name}")

        for row in hierarchical_method_bootstrap(a, b, n_bootstrap, rng):
            row.update(
                comparison_type="best_config_method_pair", test=test_name,
                method_a=method_a, method_b=method_b,
                config_a=best[method_a], config_b=best[method_b],
            )
            rows.append(row)
    return rows


def prepare_grid(group, load_predictions):
    """Keep the original grid order within each seed."""
    grid = {seed: [] for seed in sorted(group["seed"].unique())}
    for row in group.itertuples():
        predictions = load_predictions(row.method, row.config_id, row.seed)
        grid[row.seed].append((row.capacity_level, row.magnitude_level, predictions))
    return grid


def grid_scores(grid, seeds, rng=None):
    """Keep the original independent sentence draws for each grid cell."""
    rows = []
    for seed in seeds:
        for capacity, magnitude, predictions in grid[seed]:
            indices = None
            if rng is not None:
                indices = rng.integers(0, len(predictions), size=len(predictions))
            scores = aggregate_rows(predictions, indices)
            rows.append({"capacity_level": capacity, "magnitude_level": magnitude, **scores})
    return pd.DataFrame(rows)


def dominance_gap_tests(df, load_predictions, test_name, n_bootstrap, rng):
    rows = []

    for method, group in corner_groups(df):
        # Step 1: Score the original grid once.
        grid = prepare_grid(group, load_predictions)
        seeds = np.array(list(grid))
        observed_table = grid_scores(grid, seeds)
        if observed_table.empty:
            continue

        # Step 2: Share the chrF draws with chrF++ without shifting the legacy RNG stream.
        draws_by_metric = {key: [] for key in BOOTSTRAP_METRICS}
        for metric in ("sentence_chrf", *DOMAIN_METRICS):
            for _ in range(n_bootstrap):
                sample = rng.choice(seeds, size=len(seeds), replace=True)
                table = grid_scores(grid, sample, rng)
                draws_by_metric[metric].append(mean_effect(table, metric))
                if metric == "sentence_chrf":
                    draws_by_metric["sentence_chrf_pp"].append(mean_effect(table, "sentence_chrf_pp"))

        # Step 3: Report each contrast and its percentile interval.
        for metric, draws in draws_by_metric.items():
            if not draws:
                continue
            observed = mean_effect(observed_table, metric)
            intervals = {key: np.percentile([draw[key] for draw in draws], [2.5, 97.5])
                         for key in observed}
            capacity_low, capacity_high = intervals["capacity_effect"]
            magnitude_low, magnitude_high = intervals["magnitude_effect"]
            gap_low, gap_high = intervals["dominance_gap"]
            rows.append(
                {
                    "comparison_type": "capacity_vs_magnitude",
                    "method": method,
                    "test": test_name,
                    "metric": metric,
                    "capacity_axis": group["capacity_axis"].iloc[0],
                    "magnitude_axis": group["magnitude_axis"].iloc[0],
                    "magnitude_proxy_type": group["magnitude_proxy_type"].iloc[0],
                    **observed,
                    "capacity_ci_low": capacity_low,
                    "capacity_ci_high": capacity_high,
                    "magnitude_ci_low": magnitude_low,
                    "magnitude_ci_high": magnitude_high,
                    "dominance_ci_low": gap_low,
                    "dominance_ci_high": gap_high,
                    "dominance_significant_05": gap_low > 0 or gap_high < 0,
                    "n_seeds": len(seeds),
                    "n_bootstrap": n_bootstrap,
                }
            )
    return rows


def bootstrap_results(df, best, root, test, terms, scoring, n_bootstrap, rng):
    """Read each prediction file once per test set and scoring protocol."""
    seeds = sorted(df["seed"].unique())
    target_index = build_target_index(terms)

    # Reuse only the winners across comparisons. Other cells stay local to one grid.
    winners = {method: {} for method in best}

    def load_predictions(method, config_id, seed):
        if config_id == best[method] and seed in winners[method]:
            return winners[method][seed]
        return load_prepared_predictions(
            root, method, config_id, seed, test, terms, target_index, scoring
        )

    for method, config_id in best.items():
        winners[method] = {seed: load_predictions(method, config_id, seed) for seed in seeds}

    # Keep the original order of seed and sentence draws.
    method_rows = method_comparison_tests(winners, best, test, n_bootstrap, rng)
    dominance_rows = dominance_gap_tests(df, load_predictions, test, n_bootstrap, rng)
    return method_rows, dominance_rows


# Paired protocol. The functions above preserve the archived sentence metric and RNG order.
def sentence_counts(rows, terms, index, scoring, chrf_pp, comet=None):
    """Pool sufficient statistics, not averages of sentence scores."""
    predictions = [row["prediction"].strip() for row in rows]
    references = [row["reference"].strip() for row in rows]
    # One reference per sentence: the first six orders are shared, then two word orders.
    counts = chrf_pp._extract_corpus_statistics(predictions, [references])
    data = []
    for row, chars in zip(rows, counts, strict=True):
        source, pred = row["source"], row["prediction"]
        t = terminology_metrics_single(source, pred, terms, index, scoring=scoring)
        n = number_preservation([source], [pred], scoring=scoring)
        data.append([t["term_hits"], t["term_source_instances"], t["term_prediction_instances"],
                     t["term_false_positives"], n["numbers_preserved"], n["numbers_required"], *chars])
    if comet is not None:
        for item, value in zip(data, comet, strict=True):
            item.extend((value, 1))
    return np.asarray(data, dtype=float)


def corpus_metrics(counts, chrf, chrf_pp):
    scores = term_scores(*counts[:4])
    scores["number_preservation"] = counts[4] / counts[5] if counts[5] else 0.0
    # Each n-gram order has three counts. COMET, if present, follows both word orders.
    char_end = 6 + 3 * chrf.char_order
    end = char_end + 3 * chrf_pp.word_order
    scores["chrf"] = chrf._compute_score_from_stats(counts[6:char_end].tolist()).score
    scores["chrf_pp"] = chrf_pp._compute_score_from_stats(counts[6:end].tolist()).score
    values = [scores[key] for key in PAIRED_METRICS]
    if len(counts) > end:
        values.append(counts[-2] / counts[-1])
    return values


def document_counts(rows, counts, documents):
    """Keep all sentences from a sampled document together, including repeats."""
    check_alignment(documents, rows, "Equinor documents")
    ids = [row["metadata"]["en_doc_id"] for row in documents]
    if not ids or any(item is None or not str(item).strip() for item in ids):
        raise ValueError("Missing Equinor document IDs")
    groups, labels = pd.factorize(np.asarray(ids))
    pooled = np.zeros((len(labels), counts.shape[1]))
    np.add.at(pooled, groups, counts)
    return pooled


def paired_draws(counts, n_bootstrap, rng, chrf, chrf_pp):
    """Rows are seeds, columns are shared sentences. Row zero is the observed mean."""
    n_seeds, n_items, _ = counts.shape
    observed = np.array([corpus_metrics(cell.sum(axis=0), chrf, chrf_pp) for cell in counts])
    draws = [observed.mean(axis=0)]
    # Batch the same sentence multiplicities across all seeds to limit memory use.
    for start in range(0, n_bootstrap, 64):
        batch = min(64, n_bootstrap - start)
        seeds = rng.integers(n_seeds, size=(batch, n_seeds))
        indices = rng.integers(n_items, size=(batch, n_items))
        weights = np.array([np.bincount(ids, minlength=n_items) for ids in indices], dtype=float)
        totals = weights @ counts
        for i, selected in enumerate(seeds):
            scores = [corpus_metrics(totals[s, i], chrf, chrf_pp) for s in selected]
            draws.append(np.mean(scores, axis=0))
    return observed, np.asarray(draws)


def sign_flip_pvalues(deltas):
    """Exact two-sided paired test of seed differences, conditional on the test corpus."""
    n = len(deltas)
    if not 1 <= n <= 16:
        raise ValueError("Exact sign flips require 1 to 16 paired seeds")
    signs = np.array(list(product((-1, 1), repeat=n)))
    null = np.abs(signs @ deltas)
    return (null >= null[-1]).mean(axis=0)


def adjust_holm(rows):
    """Control the family of all method pairs and metrics in the requested tests."""
    adjusted = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p_value_two_sided"])):
        adjusted = max(adjusted, (len(rows) - i) * row["p_value_two_sided"])
        row["p_holm"] = min(1.0, adjusted)
        row["holm_family_size"] = len(rows)
        row["significant_05"] = row["p_holm"] < 0.05


def paired_grid(df, best, root, terms, metrics, common, reference, documents, comet):
    """Check sentence order and replay identical seed and item draws in every cell."""
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=0)
    chrf_pp = CHRF(word_order=2)
    index = build_target_index(terms)
    test = common["test"]
    # Old Step E tables have no chrF++ column. Recompute it from saved translations.
    stored = [i for i, key in enumerate(metrics) if key != "chrf_pp" or f"{test}_chrf_pp" in df]
    columns = [f"{test}_{metrics[i]}" for i in stored]
    winners, cells = {}, {}

    for (method, config), group in df.groupby(["method", "config_id"]):
        # Step 1: Pool aligned sentence counts by seed, optionally by document.
        group = group.sort_values("seed")
        counts = []
        for row in group.itertuples():
            path = root / method / config / f"seed_{row.seed}" / f"{test}_predictions.json"
            rows = read_json(path)
            if not rows:
                raise ValueError(f"No translations: {path}")
            if reference is None:
                reference = rows
            check_alignment(reference, rows, str(path))
            sentence_scores = None
            if comet is not None:
                score = comet.get((method, config, row.seed, test))
                if not score or not score.get("sentence_scores"):
                    raise ValueError(f"Run Step D with --all-seeds and repeat Step E: {path}")
                check_prediction(path, score)
                sentence_scores = score["sentence_scores"]
            values = sentence_counts(rows, terms, index, common["scoring"], chrf_pp, sentence_scores)
            if documents is not None:
                values = document_counts(rows, values, documents)
            counts.append(values)

        # Step 2: Reset the RNG per cell and verify the observed scores against Step E.
        rng = np.random.default_rng(common["bootstrap_seed"])
        observed, draws = paired_draws(np.stack(counts), common["n_bootstrap"], rng, chrf, chrf_pp)
        if not set(columns).issubset(group):
            raise ValueError("Missing scores. Repeat Step E after Step D.")
        recorded = group[columns]
        if not np.allclose(observed[:, stored], recorded.to_numpy(dtype=float), rtol=0, atol=1e-6):
            raise ValueError(f"Predictions disagree with Step E: {method}/{config}/{test}")
        cell = group.iloc[0]
        cells.setdefault(method, {})[cell.capacity_level, cell.magnitude_level] = draws
        if best[method] == config:
            winners[method] = observed, draws
    return winners, cells


def compare_winners(best, winners, metrics, common):
    """Compute paired intervals and exact seed tests for the validation winners."""
    pairs = []
    for a, b in combinations(sorted(best), 2):
        observed_a, draws_a = winners[a]
        observed_b, draws_b = winners[b]
        delta = draws_a - draws_b
        pvalues = sign_flip_pvalues(observed_a - observed_b)
        for i, metric in enumerate(metrics):
            low, high = np.percentile(delta[1:, i], [2.5, 97.5])
            pairs.append(dict(common, comparison_type="best_config_method_pair", metric=metric,
                              method_a=a, method_b=b, config_a=best[a], config_b=best[b],
                              observed_a=draws_a[0, i], observed_b=draws_b[0, i],
                              observed_delta=delta[0, i], bootstrap_mean_delta=delta[1:, i].mean(),
                              ci_low=low, ci_high=high, p_value_two_sided=pvalues[i]))
    return pairs


def grid_contrasts(df, cells, metrics, common, lora_draws):
    """Estimate main effects and interactions from the same four grid cells."""
    contrasts = []
    for method, grid in cells.items():
        effects = factorial_effects(grid["low", "low"], grid["low", "high"],
                                    grid["high", "low"], grid["high", "high"])
        info = df.loc[df.method == method].iloc[0]
        if method == "lora" and lora_draws is not None:
            lora_draws.update(effects)
        for i, metric in enumerate(metrics):
            result = dict(common, metric=metric, method=method, capacity_axis=info.capacity_axis,
                          magnitude_axis=info.magnitude_axis, magnitude_proxy_type=info.magnitude_proxy_type)
            for name, draws in effects.items():
                result[name] = draws[0, i]
                result[f"{name}_ci_low"], result[f"{name}_ci_high"] = np.percentile(draws[1:, i], [2.5, 97.5])
            contrasts.append(result)
    return contrasts


def paired_results(df, best, root, test, terms, scoring, n_bootstrap, seed, *,
                   reference=None, documents=None, comet=None, lora_draws=None):
    """Resample all configurations together. Winners are fixed by validation, never test."""
    # Step 1: Prepare matched draws across all configurations.
    metrics = (*PAIRED_METRICS, "comet") if comet is not None else PAIRED_METRICS
    common = dict(test=test, n_seeds=len(df.seed.unique()), n_bootstrap=n_bootstrap, bootstrap_seed=seed,
                  scoring=scoring, statistics="paired",
                  sampling_unit="document" if documents is not None else "sentence")
    winners, cells = paired_grid(df, best, root, terms, metrics, common, reference, documents, comet)

    # Step 2: Compare the configurations selected by validation BLEU.
    pairs = compare_winners(best, winners, metrics, common)

    # Step 3: Estimate grid effects and retain the LoRA draws for cross-model comparisons.
    contrasts = grid_contrasts(df, cells, metrics, common, lora_draws)
    return pairs, contrasts


def cross_effects(models, metrics, test, args, scoring):
    """Subtract matched draws, not the endpoints of two separate intervals."""
    rows = []
    for a, b in combinations(models, 2):
        for effect, draws in models[a].items():
            other = models[b][effect]
            for i, metric in enumerate(metrics):
                delta = draws[:, i] - other[:, i]
                low, high = np.percentile(delta[1:], [2.5, 97.5])
                rows.append(dict(test=test, metric=metric, effect=effect, backbone_a=a, backbone_b=b,
                                 effect_a=draws[0, i], effect_b=other[0, i], delta=delta[0],
                                 ci_low=low, ci_high=high, sampling_unit=args.unit, scoring=scoring,
                                 n_bootstrap=args.n_bootstrap, bootstrap_seed=args.seed))
    return rows


def test_rows(cfg, test):
    data = ROOT / cfg["paths"]["data_dir"]
    filename = cfg["evaluation"]["equinor"] if test == "equinor" else cfg["data"]["test"]
    path = data / filename
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
    else:
        rows = read_json(path)
    return [dict(source=row["source"], reference=row["target"], metadata=row.get("metadata", {}))
            for row in rows]


def run_test(studies, cfg, source, terms, scoring, args, test):
    """Replay the same seed and test-item draws across all selected backbones."""
    results, effects = {}, {}
    paired = args.statistics == "paired"
    reference = test_rows(cfg, test) if len(studies) > 1 or args.unit == "document" else None
    documents = reference if args.unit == "document" else None
    for name, (df, best, comet) in studies.items():
        folder = BACKBONES[name].folder
        inputs = df, best, source / folder, test, terms, scoring, args.n_bootstrap
        if paired:
            effects[name] = {}
            results[name] = paired_results(*inputs, args.seed, reference=reference, documents=documents,
                                           comet=comet, lora_draws=effects[name])
        else:
            results[name] = bootstrap_results(*inputs, np.random.default_rng(args.seed))
    metrics = (*PAIRED_METRICS, "comet") if args.comet else PAIRED_METRICS
    return results, cross_effects(effects, metrics, test, args, scoring)


def parse_args():
    """Validate the sampling unit and choose the default test sets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-metric", choices=["validation_bleu"], help=argparse.SUPPRESS)
    parser.add_argument("--test", choices=["npd", "equinor", "both"])
    parser.add_argument("--unit", choices=["sentence", "document"], default="sentence")
    parser.add_argument("--comet", action="store_true", help="Include Step D sentence scores")
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = report_options(parser)

    if args.n_bootstrap < 1:
        parser.error("--n-bootstrap must be positive")
    if args.statistics != "paired" and (args.unit == "document" or args.comet or args.backbone == "all"):
        parser.error("Joint, document and COMET analyses require --statistics paired")
    if args.unit == "document":
        if args.test not in (None, "equinor"):
            parser.error("Only Equinor has document IDs")
        args.test = "equinor"
    elif args.test is None:
        args.test = "both" if args.statistics == "paired" else "npd"
    return args


def load_studies(cfg, args, reports, scoring):
    """Load validation winners and verify that the LoRA grids are comparable."""
    seeds = cfg["experiment"]["seeds"]
    paired = args.statistics == "paired"
    studies = {}
    for name in selected_backbones(args.backbone):
        folder = BACKBONES[name].folder
        df, best = load_results(reports / folder, seeds, scoring,
                                grids=cfg["methods"], paired=paired, strict=args.strict)
        comet = saved_scores(study_paths(cfg, args.archive)[1], folder, seeds) if args.comet else None
        studies[name] = df, best, comet
    if len(studies) > 1:
        check_backbones({name: data[0] for name, data in studies.items()}, cfg)
    return studies


def save_results(results, reports, scoring, args):
    """Keep single-test, document and COMET reports separate."""
    # Step 1: Joint runs reuse Step E inputs, not single-model Bootstrap outputs.
    if args.backbone == "all":
        reports /= "joint"
    if (args.n_bootstrap, args.seed) != (DEFAULT_DRAWS, DEFAULT_SEED):
        reports /= f"bootstrap_{args.n_bootstrap}_seed_{args.seed}"
    tables = {}
    for test, (models, cross) in results.items():
        for name, (pairs, effects) in models.items():
            for row in pairs + effects:
                row["scoring"] = scoring
            output = reports / BACKBONES[name].folder
            if args.statistics == "paired" and args.test != "both":
                output /= "single_test"
            if args.unit == "document":
                output /= "document"
            if args.comet:
                output /= "with_comet"
            if pairs:
                tables[output / f"bootstrap_method_comparisons_{test}.csv"] = pairs
            tables[output / f"bootstrap_dominance_gaps_{test}.csv"] = effects
        if cross:
            suffix = "_with_comet" if args.comet else ""
            tables[reports / f"cross_backbone_{test}_{args.unit}{suffix}.csv"] = cross

    # Step 2: Check the entire batch before writing the first CSV.
    check_run_dirs(tables)
    for path, rows in tables.items():
        write_rows(path, rows)
        print(f"Saved {len(rows)} rows to {path}")


def main():
    # Step 1: Load the Step E reports and glossary.
    args = parse_args()
    cfg = read_config()
    source, reports, scoring = report_paths(cfg, args.archive, args.scoring, args.statistics, args.report_version)
    terms = load_term_pairs(ROOT / cfg["paths"]["data_dir"] / cfg["evaluation"]["glossary"])
    studies = load_studies(cfg, args, reports, scoring)

    # Step 2: Bootstrap each requested test set.
    tests = ("npd", "equinor") if args.test == "both" else (args.test,)
    results = {}
    comparisons = []
    for test in tests:
        models, cross = run_test(studies, cfg, source, terms, scoring, args, test)
        results[test] = models, cross
        for pairs, _ in models.values():
            comparisons.extend(pairs)

    # Step 3: Apply Holm once across all paired comparisons before saving.
    if args.statistics == "paired":
        adjust_holm(comparisons)
    save_results(results, reports, scoring, args)


if __name__ == "__main__":
    main()
