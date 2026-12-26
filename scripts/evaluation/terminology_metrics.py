"""English-to-Norwegian terminology and number preservation.

Input: aligned sources, translations and glossary pairs.
Output: sentence counts for bootstrap and pooled corpus scores.

legacy: match substrings and exact number strings.
v2: match whole terms and listed forms, and count normalized numbers.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


SCORING_VERSIONS = ("legacy", "v2")

# 1. Glossary loading and normalization

# Only v2 accepts these additional forms at word boundaries.
EN_FORMS = {
    "discovery": ("discoveries",),
    "operator": ("operators",),
    "production licence": ("production licences", "production license", "production licenses"),
    "exploration well": ("exploration wells",),
    "production well": ("production wells",),
}
NO_FORMS = {
    "funn": ("funnet", "funnene"),
    "operatør": ("operatøren", "operatører", "operatørene"),
    "utvinningstillatelse": ("utvinningstillatelsen", "utvinningstillatelser", "utvinningstillatelsene"),
    "letebrønn": ("letebrønnen", "letebrønner", "letebrønnene"),
    "produksjonsbrønn": ("produksjonsbrønnen", "produksjonsbrønner", "produksjonsbrønnene"),
    "naturgass": ("naturgassen",),
    "råolje": ("råoljen",),
}


def normalize_term(term: str) -> str:
    return " ".join(term.lower().split())


def load_term_pairs(
    path: str | Path,
    src_lang: str = "en",
    tgt_lang: str = "no",
) -> List[Tuple[str, str]]:
    """Read the NPD term dictionary or a multilingual glossary."""
    # Step 1: Extract the requested language pair in file order.
    glossary = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = []
    if isinstance(glossary, list):
        for item in glossary:
            pairs.append((item.get(src_lang) or item.get("en"), item.get(tgt_lang)))
    elif isinstance(glossary, dict):
        for source, translation in glossary.items():
            if isinstance(translation, str):
                pairs.append((source, translation))
            elif isinstance(translation, dict):
                if src_lang != "en":
                    source = translation.get(src_lang, source)
                pairs.append((source, translation.get(tgt_lang)))
    else:
        raise ValueError(f"Unsupported glossary format in {path}")

    # Step 2: Skip missing translations without removing repeated entries.
    return [(normalize_term(src), normalize_term(tgt)) for src, tgt in pairs if src and tgt]


def build_target_index(term_pairs: Sequence[Tuple[str, str]]) -> Dict[str, List[str]]:
    target_to_sources = defaultdict(list)
    for source_term, target_term in term_pairs:
        target_to_sources[target_term].append(source_term)
    return dict(target_to_sources)


# 2. Terminology evaluation

def term_scores(hits, source_count, prediction_count, false_positives):
    """Use the same precision, recall and F1 for sentences and pooled counts."""
    recall = hits / source_count if source_count else 0.0
    precision = (prediction_count - false_positives) / prediction_count if prediction_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"term_recall": recall, "term_precision": precision, "term_f1": f1}


@lru_cache(maxsize=1024)
def term_pattern(term: str, language: str):
    forms = EN_FORMS if language == "en" else NO_FORMS
    variants = (term, *forms.get(term, ()))
    alternatives = "|".join(re.escape(form) for form in variants)
    return re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)")


def matches_term(term, text, language):
    # Most entries are absent. Avoid scanning every sentence with every regex.
    forms = EN_FORMS if language == "en" else NO_FORMS
    if term not in text and term not in forms:
        return False
    return term_pattern(term, language).search(text) is not None


def terminology_metrics_single(
    source: str,
    prediction: str,
    term_pairs: Sequence[Tuple[str, str]],
    target_to_sources: Dict[str, List[str]],
    *, scoring: str = "v2",
) -> Dict[str, float]:
    # Step 1: Keep each matching glossary entry, but count each predicted term once.
    source = normalize_term(source)
    prediction = normalize_term(prediction)
    if scoring == "legacy":
        expected = [target for term, target in term_pairs if term in source]
        predicted = {term for term in target_to_sources if term in prediction}
    elif scoring == "v2":
        expected = [target for term, target in term_pairs if matches_term(term, source, "en")]
        predicted = {term for term in target_to_sources if matches_term(term, prediction, "no")}
    else:
        raise ValueError(f"Unknown scoring version: {scoring}")

    # Step 2: Recall counts matching entries. Precision counts distinct target terms.
    hits = sum(term in predicted for term in expected)
    false_positives = len(predicted.difference(expected))

    return {
        **term_scores(hits, len(expected), len(predicted), false_positives),
        "term_hits": hits,
        "term_source_instances": len(expected),
        "term_prediction_instances": len(predicted),
        "term_false_positives": false_positives,
    }


def pooled_terms(rows):
    """Pool sentence counts before computing corpus or bootstrap scores."""
    fields = ("term_source_instances", "term_prediction_instances", "term_hits", "term_false_positives")
    counts = {key: sum(row[key] for row in rows) for key in fields}
    scores = term_scores(
        counts["term_hits"], counts["term_source_instances"],
        counts["term_prediction_instances"], counts["term_false_positives"],
    )
    return scores, counts


def terminology_metrics(
    sources: Sequence[str],
    predictions: Sequence[str],
    term_pairs: Sequence[Tuple[str, str]],
    *, scoring: str = "v2",
) -> Dict[str, float]:
    # Step 1: Count glossary matches per sentence.
    target_to_sources = build_target_index(term_pairs)
    rows = [
        terminology_metrics_single(source, prediction, term_pairs, target_to_sources, scoring=scoring)
        for source, prediction in zip(sources, predictions, strict=True)
    ]

    # Step 2: Only sentences with source terms contribute to mean sentence recall.
    recalls = [row["term_recall"] for row in rows if row["term_source_instances"]]
    predicted_sentences = sum(row["term_prediction_instances"] > 0 for row in rows)
    source_coverage = len(recalls) / len(rows) if rows else 0.0

    # Step 3: Keep the historical FTA fields. FTA is pooled recall, not the sentence mean.
    scores, counts = pooled_terms(rows)
    return {
        "fta": scores["term_recall"],
        "fta_mean_sentence": sum(recalls) / len(recalls) if recalls else 0.0,
        "fta_coverage": source_coverage,
        "fta_sentences": len(recalls),
        "fta_terms_total": counts["term_source_instances"],
        **scores,
        "term_source_coverage": source_coverage,
        "term_prediction_coverage": predicted_sentences / len(rows) if rows else 0.0,
        **counts,
    }


# 3. Number preservation

NUMBER = re.compile(r"\d+(?:[.,]\d+)?(?:/\d+(?:-\d+)?)?")
NUMBER_V2 = re.compile(
    r"(?:(?<!\w)[+\-−])?"
    r"(?:\d+(?:/\d+)+(?:-\d+)?|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)(?:[.,]\d+)?|\d+(?:[.,]\d+)*)"
)


def normalized_numbers(text: str, language: str) -> Counter:
    """Keep signs, leading zeros and well IDs. Do not round through float."""
    counts = Counter()
    for token in NUMBER_V2.findall(text):
        value = "".join(token.split()).replace("−", "-")
        if "/" not in value:
            # English 1,234.5 and Norwegian 1 234,5 denote the same quantity.
            if language == "en" and re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", value):
                value = value.replace(",", "")
            elif value.count(",") == 1 and "." not in value:
                value = value.replace(",", ".")
        counts[value] += 1
    return counts


def number_preservation(sources: Iterable[str], predictions: Iterable[str], *,
                        scoring: str = "v2") -> Dict[str, float]:
    """Measure source-number recall, not precision or factual correctness."""
    if scoring not in SCORING_VERSIONS:
        raise ValueError(f"Unknown scoring version: {scoring}")
    total = 0
    preserved = 0

    # Step 1: Match numbers within each sentence. Only v2 requires matching counts.
    for source, prediction in zip(sources, predictions, strict=True):
        if scoring == "legacy":
            source_numbers = NUMBER.findall(source)
            prediction_numbers = set(NUMBER.findall(prediction))
            total += len(source_numbers)
            preserved += sum(number in prediction_numbers for number in source_numbers)
        else:
            required = normalized_numbers(source, "en")
            translated = normalized_numbers(prediction, "no")
            total += required.total()
            preserved += (required & translated).total()

    # Step 2: Pool counts rather than averaging sentence-level percentages.
    return {
        "numbers_required": total,
        "numbers_preserved": preserved,
        "number_preservation": preserved / total if total else 0.0,
    }


# 4. Domain evaluation

def domain_scores(sources, predictions, term_pairs, *, scoring):
    """Use one protocol for both live translations and saved predictions."""
    scores = terminology_metrics(sources, predictions, term_pairs, scoring=scoring)
    scores.update(number_preservation(sources, predictions, scoring=scoring))
    return scores
