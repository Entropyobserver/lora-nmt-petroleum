import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiment import job_attempt, read_json, run_root

DEFAULT_TRAIN = ROOT / "data" / "final_splits_npd" / "train.json"
DEFAULT_TEST = ROOT / "data" / "final_splits_npd" / "test.json"
DEFAULT_PREDICTIONS = run_root() / "exp5_final_eval"
DEFAULT_OUTPUT_DIR = run_root() / "figures" / "exp5_final_eval" / "contamination_overlap"


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(str(text).lower())


def ngrams(tokens: Sequence[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def build_ngram_set(sentences: Iterable[str], n: int) -> set:
    grams = set()
    for sentence in sentences:
        grams.update(ngrams(tokenize(sentence), n))
    return grams


def overlap_counts(sentence, train_grams, n):
    counts = ngrams(tokenize(sentence), n)
    matches = sum(count for gram, count in counts.items() if gram in train_grams)
    return matches, sum(counts.values())


def corpus_overlap(train_sentences: List[str], test_sentences: List[str], n: int) -> Dict[str, float]:
    train_grams = build_ngram_set(train_sentences, n)
    total = overlap = 0
    for sentence in test_sentences:
        matches, count = overlap_counts(sentence, train_grams, n)
        total += count
        overlap += matches

    ratio = overlap / total if total else 0.0
    return {
        "n": n,
        "test_ngram_count": total,
        "overlap_count": overlap,
        "overlap_ratio": ratio,
    }


def sentence_overlap_rows(train_sentences, test_rows, field, n):
    train_grams = build_ngram_set(train_sentences, n)
    rows = []
    for idx, row in enumerate(test_rows):
        matches, total = overlap_counts(row[field], train_grams, n)
        rows.append({
            "index": idx,
            "overlap_ratio": matches / total if total else 0.0,
            "source": row.get("source", ""),
            "target": row.get("target", row.get("reference", "")),
        })
    return rows


def exact_duplicate_count(train_sentences: List[str], test_sentences: List[str]) -> int:
    normalized_train = {" ".join(tokenize(sentence)) for sentence in train_sentences}
    return sum(1 for sentence in test_sentences if " ".join(tokenize(sentence)) in normalized_train)


def evaluate_subset(rows, indices):
    """Compare subsets with sacreBLEU. Dividing by 100 matches the scale, not the BLEU implementation."""
    import sacrebleu

    if not indices:
        return {"count": 0}
    preds = [rows[i]["prediction"] for i in indices]
    refs = [[rows[i]["reference"] for i in indices]]
    return {
        "count": len(indices),
        "bleu": sacrebleu.corpus_bleu(preds, refs).score / 100,
        "chrf": sacrebleu.corpus_chrf(preds, refs, word_order=0).score,
        "chrf_pp": sacrebleu.corpus_chrf(preds, refs, word_order=2).score,
        "metric_backend": f"sacrebleu {sacrebleu.__version__}, BLEU / 100, chrF, chrF++",
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure train/test n-gram overlap and filtered BLEU for contamination analysis."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--overlap-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sentence-n", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def measure_overlap(args, train_rows, test_rows):
    """Compare both sides of the corpus, but filter by reference overlap only."""
    train_sources = [row["source"] for row in train_rows]
    train_targets = [row["target"] for row in train_rows]
    test_sources = [row["source"] for row in test_rows]
    test_targets = [row["target"] for row in test_rows]

    target_overlap = [corpus_overlap(train_targets, test_targets, n) for n in range(1, 5)]
    source_overlap = [corpus_overlap(train_sources, test_sources, n) for n in range(1, 5)]

    sentence_rows = sentence_overlap_rows(train_targets, test_rows, field="target", n=args.sentence_n)
    clean_indices = [int(row["index"]) for row in sentence_rows if row["overlap_ratio"] <= args.threshold]
    contaminated_indices = [
        int(row["index"]) for row in sentence_rows if row["overlap_ratio"] > args.threshold
    ]

    top_rows = sorted(sentence_rows, key=lambda row: row["overlap_ratio"], reverse=True)[:25]

    report = {
        "settings": {
            "train_path": str(args.train),
            "test_path": str(args.test),
            "predictions_path": str(args.predictions),
            "sentence_overlap_n": args.sentence_n,
            "sentence_overlap_threshold": args.threshold,
        },
        "data": {
            "train_sentences": len(train_rows),
            "test_sentences": len(test_rows),
            "exact_source_duplicates": exact_duplicate_count(train_sources, test_sources),
            "exact_target_duplicates": exact_duplicate_count(train_targets, test_targets),
        },
        "target_reference_overlap": target_overlap,
        "source_overlap": source_overlap,
        "sentence_filter": {
            "clean_count": len(clean_indices),
            "contaminated_count": len(contaminated_indices),
            "contaminated_ratio": len(contaminated_indices) / len(test_rows) if test_rows else 0.0,
        },
    }
    return report, top_rows, clean_indices, contaminated_indices


def score_predictions(predictions, test_rows, clean_indices, contaminated_indices):
    """Check sentence alignment before comparing the same subsets for every seed."""
    files = [predictions]
    if predictions.is_dir():
        # A stopped job may have saved predictions before its evaluation finished.
        files = []
        for folder in sorted(predictions.glob("seed_*")):
            original, retry = job_attempt(folder)
            if retry.exists():
                continue
            if folder != original and not (folder / "evaluation/cost.json").is_file():
                raise ValueError(f"Unfinished retry: {folder}")
            if (folder / "test_predictions.json").is_file():
                files.append(folder / "test_predictions.json")
    if not files:
        raise FileNotFoundError(f"No seed predictions in {predictions}; use --overlap-only for data checks")

    results = {}
    for path in files:
        rows = read_json(path)
        if len(rows) != len(test_rows) or any(
            p["source"] != t["source"] or p["reference"] != t["target"]
            for p, t in zip(rows, test_rows)
        ):
            raise ValueError(f"Prediction and test rows do not align: {path}")
        full = evaluate_subset(rows, range(len(rows)))
        clean = evaluate_subset(rows, clean_indices)
        metrics = {"full": full, "clean": clean,
                   "contaminated": evaluate_subset(rows, contaminated_indices)}
        if clean["count"]:
            for key in ("bleu", "chrf", "chrf_pp"):
                metrics[f"{key}_drop_full_minus_clean"] = full[key] - clean[key]
        original, _ = job_attempt(path.parent)
        results[original.name] = metrics
    return results


def save_report(args, report, top_rows):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "sentence_overlap_top25.csv", top_rows)
    report_path = args.output_dir / "overlap_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Saved report: {report_path}")
    for title, key in (
        ("Target/reference overlap, relevant for BLEU inflation:", "target_reference_overlap"),
        ("Source/source overlap, relevant for split reuse:", "source_overlap"),
    ):
        print(f"\n{title}")
        for row in report[key]:
            print(f"  {row['n']}-gram: {row['overlap_ratio']:.3f} ({row['overlap_ratio'] * 100:.1f}%)")

    count = report["sentence_filter"]["contaminated_count"]
    total = report["data"]["test_sentences"]
    print(
        f"\nFiltered {count} / {total} test sentences "
        f"with >{args.threshold:.0%} {args.sentence_n}-gram target/reference overlap."
    )
    for seed, metrics in report.get("filtered_metrics", {}).items():
        print(seed, metrics)


def main() -> None:
    # Step 1: Load the training and test pairs.
    args = parse_args()
    train = read_json(args.train)
    test = read_json(args.test)

    # Step 2: Split test sentences by their reference overlap.
    report, top_rows, clean, contaminated = measure_overlap(args, train, test)

    # Step 3: Score saved translations only when requested.
    if not args.overlap_only:
        report["filtered_metrics"] = score_predictions(args.predictions, test, clean, contaminated)

    # Step 4: Write the overlap report and the 25 closest matches.
    save_report(args, report, top_rows)


if __name__ == "__main__":
    main()
