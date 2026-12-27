"""Shared translation training loop for LoRA, other PEFT methods and full fine-tuning.

Input:
    Train and validation rows with source and target strings.
    Training and generation settings from the experiment script.

Output under each job's training/ directory:
    cost.json or pruned_cost.json   Time, peak memory, parameter counts and method settings
    final_model/                    Optional model or adapter and tokenizer

The caller receives the model and validation scores. Test generation is
outside the training timer in LoRA Experiments 5-6 and the PEFT study.
"""

import gc
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

from scripts.evaluation.base_evaluator import BaseEvaluator, check_scores
from scripts.runtime_cost import elapsed, finish_cost, log_cost, start_cost


os.environ["TOKENIZERS_PARALLELISM"] = "false"


def cached_snapshot(repo: str, cache: Path) -> Path:
    """Find one usable local revision, never combining files from different snapshots."""
    # Step 1: Check the files required by each tokenizer and the model weights.
    def present(path):
        return path.is_file() and path.stat().st_size > 0

    def complete(folder):
        if not present(folder / "config.json"):
            return False
        if repo.startswith("Helsinki-NLP/"):
            files = ("source.spm", "target.spm", "vocab.json")
        elif repo.startswith("facebook/m2m100"):
            files = ("sentencepiece.bpe.model", "vocab.json")
        else:
            files = ("tokenizer_config.json",)
            if not any(present(folder / name) for name in ("tokenizer.json", "sentencepiece.bpe.model")):
                return False
        if not all(present(folder / name) for name in files):
            return False
        for weight in ("model.safetensors", "pytorch_model.bin"):
            if present(folder / weight):
                return True
            index = folder / f"{weight}.index.json"
            if present(index):
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                return bool(shards) and all(present(folder / shard) for shard in shards)
        return False

    # Step 2: Prefer the active revision in either cache. Reject ambiguous fallbacks.
    candidates = {}
    for root in (cache, cache / "hub"):
        model = root / ("models--" + repo.replace("/", "--"))
        ref = model / "refs/main"
        revision = ref.read_text(encoding="utf-8").strip() if present(ref) else None
        for folder in (model / "snapshots").glob("*"):
            if complete(folder):
                if folder.name == revision:
                    return folder
                candidates.setdefault(folder.name, folder)
    if len(candidates) != 1:
        raise FileNotFoundError(f"{repo}: no usable main revision, found {len(candidates)} complete "
                                f"alternatives in {cache} and {cache / 'hub'}")
    return next(iter(candidates.values()))


def training_defaults(cfg: dict, run_dir: Path, seed: int) -> dict:
    """Translate the selected schedule into trainer settings without choosing a study."""
    # Step 1: Share the batch, decoding and checkpoint setup.
    training = cfg["training"]
    generation = cfg["generation"]
    max_length = cfg["model"].get("max_length", 128)
    shared = ("epochs", "batch_size", "early_stopping_patience", "fp16", "eval_strategy", "save_strategy")
    settings = {
        **{key: training[key] for key in shared},
        "output_dir": str(run_dir / "training"),
        "seed": seed,
        "gradient_accumulation_steps": training.get("grad_accumulation", 4),
        "validation_reference": cfg.get("validation_reference", "raw"),
        "max_length": max_length,
        "generation_max_length": generation.get("max_length", max_length),
        "generation_num_beams": generation["num_beams"],
        "save_total_limit": 1,
        "save_final_model": True,
    }

    # Step 2: A method can supply its own learning rate after these defaults.
    if "lr" in training:
        settings["learning_rate"] = training["lr"]
    for key in (
        "warmup_ratio", "warmup_steps", "eval_steps", "save_steps",
        "early_stopping_threshold", "use_cache",
    ):
        if key in training:
            settings[key] = training[key]
    return settings


def comparison_settings(cfg: dict, method: str, seed: int, run_dir: Path) -> dict:
    """Use the same LoRA and full fine-tuning settings in Experiment 6 and GPU checks."""
    settings = training_defaults(cfg, run_dir, seed)
    if method == "lora":
        settings.update(cfg["lora"])
    elif method == "ft":
        # Keep the best weights for evaluation, but omit optimizer and scheduler state.
        settings.update(
            learning_rate=cfg["training"]["ft_lr"], fp16=False,
            save_only_model=True, save_final_model=False,
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    return settings


class BaseTrainer(ABC):
    """Subclasses choose which weights to train. The experiment selects the schedule."""

    default_export = False
    source_prefix = ""

    @classmethod
    def from_config(cls, cfg: dict):
        model = cfg["model"]
        name = model["pretrained"]
        cache = os.getenv("MT_OIL_MODEL_CACHE")
        if cache and not Path(name).is_dir():
            name = str(cached_snapshot(name, Path(cache)))
            print(f"Offline checkpoint: {name}")
        return cls(model_name=name, src_lang=model["src_lang"], tgt_lang=model["tgt_lang"])

    def __init__(self, model_name: str, src_lang: str, tgt_lang: str):
        self.model_name = model_name
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Step 1: Marian selects Bokmal on the source side, before tokenization.
        if isinstance(self.tokenizer, MarianTokenizer):
            token = f">>{tgt_lang}<<"
            if token not in self.tokenizer.supported_language_codes:
                raise ValueError(f"{model_name} does not support the target prefix {token}")
            self.source_prefix = token + " "
        else:
            self.tokenizer.src_lang = src_lang
            self.tokenizer.tgt_lang = tgt_lang

        self.evaluator = BaseEvaluator(use_comet=False)

    @abstractmethod
    def setup_model(self, **kwargs):
        """Return a fresh backbone with the appropriate trainable parameters."""

    def load_frozen_backbone(self):
        """Load a frozen seq2seq model before adding any trainable weights."""
        model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name, torch_dtype=torch.float16, device_map="auto",
        )
        return model.requires_grad_(False)

    # 1. Data preparation

    def encode_sources(self, sources, **options):
        """Use the same language signal for training, validation and test translation."""
        if self.source_prefix:
            sources = [self.source_prefix + text for text in sources]
        else:
            self.tokenizer.src_lang = self.src_lang
        return self.tokenizer(sources, truncation=True, **options)

    def tokenize(self, examples: Dict) -> Dict:
        # Step 1: Prefix only the model input. Keep the original text for scoring.
        max_length = getattr(self, "max_length", 128)
        model_inputs = self.encode_sources(examples["source"], max_length=max_length, padding=False)

        # Step 2: Encode unmodified references with the target tokenizer.
        if not self.source_prefix:
            self.tokenizer.tgt_lang = self.tgt_lang
        labels = self.tokenizer(
            text_target=examples["target"],
            max_length=max_length,
            truncation=True,
            padding=False,
        )

        # Ignore padding tokens in the loss.
        model_inputs["labels"] = [
            [(token if token != self.tokenizer.pad_token_id else -100) for token in label]
            for label in labels["input_ids"]
        ]
        return model_inputs

    def prepare_datasets(self, train_data: List[Dict], val_data: List[Dict]):
        def encode(rows):
            dataset = Dataset.from_list(rows)
            return dataset.map(self.tokenize, batched=True, remove_columns=dataset.column_names)

        return encode(train_data), encode(val_data)

    # 2. Validation and checkpoint schedule

    def forced_bos_token_id(self):
        if self.source_prefix:
            return None
        # M2M100 uses language IDs (en/no), NLLB uses language tokens.
        if hasattr(self.tokenizer, "get_lang_id"):
            return self.tokenizer.get_lang_id(self.tgt_lang)
        return self.tokenizer.convert_tokens_to_ids(self.tgt_lang)

    def configure_generation(self, model, config=None):
        token = self.forced_bos_token_id()
        for settings in (model.config, model.generation_config):
            settings.forced_bos_token_id = token
            if config and "use_cache" in config:
                settings.use_cache = config["use_cache"]

    def training_args(self, config: Dict) -> Seq2SeqTrainingArguments:
        # A run without checkpoints evaluates its final step.
        save_strategy = config.get("save_strategy", "epoch")
        return Seq2SeqTrainingArguments(
            output_dir=config["output_dir"],
            seed=config.get("seed", 42),
            num_train_epochs=config.get("epochs", 3),
            per_device_train_batch_size=config.get("batch_size", 4),
            per_device_eval_batch_size=config.get("batch_size", 4),
            gradient_accumulation_steps=config.get("gradient_accumulation_steps", 4),
            learning_rate=config.get("learning_rate", 5e-4),
            weight_decay=config.get("weight_decay", 0.01),
            warmup_ratio=config.get("warmup_ratio", 0.0),
            warmup_steps=config.get("warmup_steps", 0),
            max_grad_norm=config.get("max_grad_norm", 1.0),
            fp16=config.get("fp16", True),
            dataloader_pin_memory=False,
            dataloader_num_workers=0,
            eval_strategy=config.get("eval_strategy", "epoch"),
            eval_steps=config.get("eval_steps"),
            metric_for_best_model=config.get("metric_for_best_model", "bleu"),
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=config.get("generation_max_length", config.get("max_length", 128)),
            generation_num_beams=config.get("generation_num_beams", 5),
            save_strategy=save_strategy,
            save_steps=config.get("save_steps", 500),
            save_total_limit=config.get("save_total_limit", 2),
            save_only_model=config.get("save_only_model", False),
            load_best_model_at_end=save_strategy != "no",
            logging_steps=config.get("logging_steps", 50),
            remove_unused_columns=False,
            skip_memory_metrics=True,  # Only the cost recorder should reset the CUDA peak.
            report_to=[],
        )

    def training_callbacks(self, config: Dict) -> list:
        """ASHA controls Stage 1. A patience of zero disables ordinary early stopping."""
        if "pruning_callback" in config:
            return [config["pruning_callback"]]
        if not config.get("early_stopping_patience"):
            return []
        return [
            EarlyStoppingCallback(
                early_stopping_patience=config["early_stopping_patience"],
                early_stopping_threshold=config.get("early_stopping_threshold", 0.001),
            )
        ]

    # 3. Training and validation

    def train(self, train_data: List[Dict], val_data: List[Dict], config: Dict, *, logger=None) -> Dict:
        """Return the model, validation scores and measured training cost."""
        # Step 1: Seed before creating the adapter, not only when Trainer starts.
        output_dir = Path(config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=False)

        # Release the previous run's model before loading a fresh backbone.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        set_seed(config["seed"])
        self.max_length = config.get("max_length", 128)
        model = self.setup_model(**config)

        # Step 2: Use the same target language during validation and test generation.
        self.configure_generation(model, config)

        # Step 3: Use full references in both studies unless reproducing legacy PEFT.
        self.validation_references = None
        if config.get("validation_reference", "raw") == "raw":
            self.validation_references = [row["target"] for row in val_data]
        train_dataset, val_dataset = self.prepare_datasets(train_data, val_data)

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=model,
            padding=True,
        )

        # Step 4: Connect generated translations to the validation metrics.
        trainer = Seq2SeqTrainer(
            model=model,
            args=self.training_args(config),
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
            callbacks=self.training_callbacks(config),
        )

        # Step 5: Time training and validation, excluding model setup and tokenization.
        # Record only the method settings supplied for this run, including empty lists.
        method_keys = (
            "r", "alpha", "dropout", "target_modules", "feedforward_modules",
            "reduction_factor", "adapter_type", "num_virtual_tokens", "bias_scope",
        )
        details = {
            "seed": config["seed"],
            "train_samples": len(train_data),
            "validation_samples": len(val_data),
            "fp16": trainer.args.fp16,
            "learning_rate": trainer.args.learning_rate,
            **{key: config[key] for key in method_keys if key in config},
        }
        # Only Optuna trials can be pruned. Other failures propagate unchanged.
        pruning_errors = ()
        if "pruning_callback" in config:
            from optuna import TrialPruned

            pruning_errors = (TrialPruned,)

        cost = start_cost(model)
        try:
            trainer.train()
        except pruning_errors:
            pruned_cost = finish_cost(
                cost, output_dir / "pruned_cost.json", status="pruned",
                scope="training_until_pruned", time_key="training_wall_seconds",
                steps=trainer.state.global_step, **details,
            )
            if logger is not None:
                log_cost(logger, pruned_cost)
            raise

        # Step 6: Score the restored best checkpoint (the last step for Stage 1).
        eval_result = trainer.evaluate()
        before_export = elapsed(cost)
        result = {
            "model": model,
            "trainer": trainer,
            "bleu": eval_result["eval_bleu"],
            "chrf": eval_result["eval_chrf"],
            "chrf_pp": eval_result["eval_chrf_pp"],
            "loss": eval_result["eval_loss"],
        }
        check_scores(result, loss=True)

        # Step 7: Record both the pre-export time and the full time including any save.
        export = config.get("save_final_model", self.default_export)
        if export:
            final_path = output_dir / "final_model"
            final_path.mkdir()
            trainer.save_model(str(final_path))
            result["final_model_path"] = str(final_path)
        result["cost"] = finish_cost(
            cost, output_dir / "cost.json", time_key="training_wall_seconds",
            scope="training_validation_and_final_save_excludes_model_setup" if export
            else "training_validation_excludes_setup_and_final_save",
            train_validation_seconds=before_export, final_export=export,
            steps=trainer.state.global_step, val_bleu=result["bleu"], val_chrf=result["chrf"],
            val_chrf_pp=result["chrf_pp"], **details,
        )
        return result

    # 4. Validation scoring and test generation

    def compute_metrics(self, eval_pred) -> Dict:
        """Use the validation protocol of the selected study."""
        predictions, labels = eval_pred

        if isinstance(predictions, tuple):
            predictions = predictions[0]
        if predictions.ndim == 3:
            predictions = np.argmax(predictions, axis=-1)

        predictions = np.where(predictions == -100, self.tokenizer.pad_token_id, predictions)
        decoded = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        if self.validation_references is None:
            labels = np.where(labels == -100, self.tokenizer.pad_token_id, labels)
            references = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
            scores = self.evaluator.compute_bleu(decoded, references)
            scores.update(self.evaluator.compute_chrf(decoded, references))
        else:
            scores = self.evaluator.evaluate_all([], decoded, self.validation_references)
        return {key: scores[key] for key in ("bleu", "chrf", "chrf_pp")}

    def generate_predictions(
        self,
        model,
        dataset,
        config: dict,
        batch_size: int = 8,
    ) -> List[str]:
        """Translate in dataset order so each prediction matches its original reference."""
        # Step 1: Disable training-time dropout even when called outside Trainer.
        model.eval()
        predictions = []
        device = next(model.parameters()).device
        forced_bos_token_id = self.forced_bos_token_id()

        # Step 2: Translate batches in file order for paired evaluation.
        for i in range(0, len(dataset), batch_size):
            batch = dataset.samples[i : i + batch_size]
            sources = [sample.source for sample in batch]

            inputs = self.encode_sources(
                sources,
                return_tensors="pt",
                max_length=config["max_length"],
                padding=True,
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_length=config["generation_max_length"],
                    num_beams=config["generation_num_beams"],
                    forced_bos_token_id=forced_bos_token_id,
                )

            predictions.extend(
                self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            )

        return predictions
