"""Shared translation metrics for LoRA and PEFT.

Input: predictions and references in the same order, plus sources for COMET.
Output: BLEU (0-1), chrF and chrF++ (0-100), COMET status and optional scores.
"""

import math
from typing import Dict, List

import numpy as np


def check_bleu(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"Invalid BLEU: {value!r}")


def check_scores(row, prefix="", *, loss=False):
    """Reject missing/non-finite metrics before ranking or aggregating seeds."""
    check_bleu(row.get(prefix + "bleu"))
    bounds = {"chrf": 100}
    # Historical records predate chrF++. Never substitute chrF for a missing score.
    if prefix + "chrf_pp" in row:
        bounds["chrf_pp"] = 100
    if loss or prefix + "loss" in row:
        bounds["loss"] = math.inf
    for name, upper in bounds.items():
        key = prefix + name
        value = row.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= upper):
            raise ValueError(f"Invalid {key}: {value!r}")


def log_scores(logger, split, scores):
    """Report both corpus scores for the same translations."""
    logger.info("%s BLEU=%.4f  chrF=%.2f  chrF++=%.2f",
                split, scores["bleu"], scores["chrf"], scores["chrf_pp"])


def get_texts(dataset):
    """Keep sources and references in the same order as the model inputs."""
    sources = [sample.source for sample in dataset.samples]
    references = [sample.target for sample in dataset.samples]
    return sources, references


def translate_and_score(trainer, model, dataset, settings, evaluator, texts=None):
    """Translate a test split and score it against the original references.

    Experiment 5 and PEFT pass texts prepared before the evaluation timer starts.
    Experiment 6 leaves texts unset, so its timer includes text extraction.
    """
    # Step 1: Translate in dataset order.
    predictions = trainer.generate_predictions(model, dataset, settings)

    # Step 2: Reuse the supplied sentence pairs or read them from the dataset.
    sources, references = texts if texts is not None else get_texts(dataset)
    scores = evaluator.evaluate_all(sources, predictions, references)
    return scores, predictions


class BaseEvaluator:
    def __init__(
        self,
        use_comet: bool = False,
        comet_model: str = "Unbabel/wmt22-comet-da",
    ):
        # Reading saved scores does not require the evaluation models.
        import evaluate

        self.bleu = evaluate.load("bleu")
        self.chrf = evaluate.load("chrf")
        self.use_comet = use_comet
        self.comet_model = None

        if self.use_comet:
            try:
                from comet import download_model, load_from_checkpoint
                self.comet_model = load_from_checkpoint(download_model(comet_model))
            except Exception as e:
                print(f"COMET loading failed: {e}")
                # Keep the request visible so the job records a missing score.
                self.comet_model = None

    def compute_bleu(self, predictions: List[str], references: List[str]) -> Dict:
        """Use Hugging Face Evaluate BLEU, not the sacreBLEU used for overlap analysis."""
        result = self.bleu.compute(
            predictions=predictions,
            references=[[ref] for ref in references],
        )
        # The historical bleu_1 to bleu_4 fields store n-gram precisions.
        precisions = result["precisions"]
        return {
            "bleu":   result["bleu"],
            "bleu_1": precisions[0] if precisions else 0.0,
            "bleu_2": precisions[1] if len(precisions) > 1 else 0.0,
            "bleu_3": precisions[2] if len(precisions) > 2 else 0.0,
            "bleu_4": precisions[3] if len(precisions) > 3 else 0.0,
        }

    def compute_chrf(self, predictions: List[str], references: List[str]) -> Dict:
        """Score the same translations twice. Only chrF++ includes word n-grams."""
        chrf = self.chrf.compute(predictions=predictions, references=references, word_order=0)
        chrf_pp = self.chrf.compute(predictions=predictions, references=references, word_order=2)
        return {"chrf": chrf["score"], "chrf_pp": chrf_pp["score"]}

    def compute_comet(
        self,
        sources: List[str],
        predictions: List[str],
        references: List[str],
        *,
        keep_sentences: bool = False,
    ) -> Dict:
        if not self.use_comet or self.comet_model is None:
            status = "load_failed" if self.use_comet else "not_requested"
            return {"comet": None, "comet_std": None, "comet_status": status}

        # Step 1: Match each source with exactly one prediction and reference.
        comet_data = [
            {"src": src, "mt": pred, "ref": ref}
            for src, pred, ref in zip(sources, predictions, references, strict=True)
        ]

        # Step 2: Check that COMET returned one score per sentence.
        try:
            result = self.comet_model.predict(
                comet_data,
                batch_size=4,
                accelerator="auto",
            )
            score = float(result["system_score"])
            if len(result["scores"]) != len(comet_data):
                raise ValueError("COMET did not score every sentence")
            # Step 3: Measure variation across sentences in this run, not across seeds.
            std = float(np.std(result["scores"]))
            if not math.isfinite(score) or not math.isfinite(std):
                return {"comet": None, "comet_std": None, "comet_status": "non_finite"}
            metrics = {"comet": score, "comet_std": std, "comet_status": "ok"}
            if keep_sentences:
                metrics["sentence_scores"] = [float(value) for value in result["scores"]]
            return metrics
        except Exception as e:
            print(f"COMET prediction failed: {e}")
            return {"comet": None, "comet_std": None, "comet_status": "prediction_failed"}

    def evaluate_all(
        self,
        sources: List[str],
        predictions: List[str],
        references: List[str],
    ) -> Dict:
        # Step 1: Check input lengths. Only COMET requires source sentences.
        if len(predictions) != len(references):
            raise ValueError("predictions and references must have the same length")
        if self.use_comet and len(sources) != len(predictions):
            raise ValueError("sources, predictions, and references must have the same length")

        # Step 2: Remove surrounding whitespace before scoring.
        sources = [s.strip() for s in sources]
        predictions = [p.strip() for p in predictions]
        references = [r.strip() for r in references]

        # Step 3: Compute and validate the corpus scores.
        metrics = {}
        metrics.update(self.compute_bleu(predictions, references))
        metrics.update(self.compute_chrf(predictions, references))
        check_scores(metrics)

        # Step 4: Keep all corpus scores even if COMET fails.
        # When COMET is disabled, historical reports include only its status.
        if self.use_comet:
            metrics.update(self.compute_comet(sources, predictions, references))
        else:
            metrics["comet_status"] = "not_requested"

        return metrics
