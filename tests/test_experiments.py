"""CPU-only integration checks. No pretrained model or network is needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml

from experiments.lora import a_data_scaling as scaling
from experiments.lora import b_gridsearch as grid
from experiments.lora import c_optuna_stage1 as stage1
from experiments.lora import c_optuna_stage2 as stage2
from experiments.lora import d_final_eval as final
from experiments.lora import e_lora_vs_ft as compare
from experiments.peft import a_train_peft as diagnostic
from experiments.peft import peft_config as registry
from scripts.data.data_loader import DataManager
from scripts.data.dataset import TranslationDataset, TranslationSample
from scripts.model.base_trainer import BaseTrainer, comparison_settings


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        cuda = patch("torch.cuda.is_available", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.log = Mock()
        self.trainer = Mock()
        self.cost = dict(
            status="completed", seed=42, gpu_name="Mock GPU", peak_allocated_memory_mib=1024,
            training_wall_seconds=7, train_validation_seconds=5, final_export=True,
            trainable_parameters=25, total_parameters=100,
        )
        self.trainer.train.return_value = dict(model=None, bleu=.61, chrf=78, chrf_pp=76, loss=.7, cost=self.cost)
        self.trainer.generate_predictions.return_value = ["prediction"]

    def assert_cost_logs(self, training=1, evaluation=0):
        messages = [call.args[0] % call.args[1:] for call in self.log.info.call_args_list]
        self.assertEqual(sum("Training + validation: 5.00 s" in m for m in messages), training)
        self.assertEqual(sum("Test evaluation" in m for m in messages), evaluation)

    def test_chrf_orders_use_the_same_translations(self):
        from sacrebleu.metrics import CHRF
        from scripts.evaluation.base_evaluator import BaseEvaluator

        # Step 1: Use real corpus scoring without downloading an Evaluate module.
        evaluator = BaseEvaluator.__new__(BaseEvaluator)
        evaluator.chrf = Mock()

        def score(predictions, references, word_order):
            return {"score": CHRF(word_order=word_order).corpus_score(predictions, [references]).score}

        evaluator.chrf.compute.side_effect = score
        predictions, references = ["olje felt", "gass"], ["oljefelt", "gass"]
        metrics = evaluator.compute_chrf(predictions, references)

        # Step 2: Word boundaries change chrF++ but not the character-only score.
        self.assertAlmostEqual(metrics["chrf"], 100)
        self.assertLess(metrics["chrf_pp"], metrics["chrf"])
        self.assertEqual([call.kwargs["word_order"] for call in evaluator.chrf.compute.call_args_list], [0, 2])

    def test_gpu_smoke_requires_one_l40s(self):
        from ci.check import check_gpu

        with self.assertRaisesRegex(RuntimeError, "one visible L40S"):
            check_gpu("lora", self.cfg)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=1), \
                patch("torch.cuda.get_device_name", return_value="NVIDIA A100"), \
                self.assertRaisesRegex(RuntimeError, "Expected L40S"):
            check_gpu("peft", self.cfg)

    def test_gpu_smoke_checks_updates_without_saving_models(self):
        from ci.check import smoke_settings, train_smoke

        # Step 1: A skipped update or a CPU optimizer must not pass.
        weight = Mock(is_cuda=True, requires_grad=True)
        optimizer = SimpleNamespace(state={weight: {"step": 0}})
        self.trainer.train.return_value["trainer"] = SimpleNamespace(optimizer=optimizer)
        del self.cfg["data"]["test"]
        with patch.object(diagnostic, "get_trainer", return_value=self.trainer):
            lora = dict(smoke_settings("lora", self.cfg, self.out))
            self.assertEqual(list(lora), ["lora", "full_ft"])
            with self.assertRaisesRegex(RuntimeError, "no CUDA optimizer update"):
                train_smoke(self.cfg, "lora", lora["lora"])
            optimizer.state[weight]["step"] = 1
            weight.is_cuda = False
            with self.assertRaisesRegex(RuntimeError, "no CUDA optimizer update"):
                train_smoke(self.cfg, "full_ft", lora["full_ft"])

            # Step 2: Check every method against the real configuration and NPD splits.
            weight.is_cuda = True
            cfg = registry.read_config()
            peft = dict(smoke_settings("peft", cfg, self.out))
            self.assertEqual(list(peft), list(registry.ALL_METHODS))
            for method, settings in peft.items():
                train_smoke(cfg, method, settings)
                self.assertTrue(Path(settings["output_dir"]).is_relative_to(self.out))
                self.assertFalse(settings["save_final_model"])
                self.assertEqual(settings["save_strategy"], "no")
                self.assertEqual(settings["warmup_steps"], 0)
                self.assertTrue(settings["fp16"])

    def test_experiment_overrides_stay_local(self):
        ft = comparison_settings(self.cfg, "ft", 42, self.out)
        lora = comparison_settings(self.cfg, "lora", 42, self.out)

        self.assertEqual(lora["save_total_limit"], 1)
        self.assertEqual(lora["r"], self.cfg["lora"]["r"])
        self.assertNotIn("r", ft)
        self.assertFalse(ft["fp16"])
        for settings in (ft, lora):
            options = BaseTrainer.training_args(None, settings)
            self.assertEqual(options.save_only_model, settings is ft)
            self.assertEqual(options.save_strategy, "epoch")
            self.assertTrue(options.load_best_model_at_end)
            self.assertEqual(options.metric_for_best_model, "bleu")
        self.assertEqual(ft["learning_rate"], self.cfg["training"]["ft_lr"])
        self.assertEqual(lora["learning_rate"], self.cfg["training"]["lr"])
        for settings in (ft, lora):
            self.assertEqual(settings["generation_num_beams"], self.cfg["generation"]["num_beams"])
            self.assertEqual(settings["warmup_ratio"], self.cfg["training"]["warmup_ratio"])

    def test_stage2_rejects_repeated_candidates(self):
        folder = self.out / "exp3_optuna_stage1"
        folder.mkdir()
        candidate = dict(r=8, alpha=64, dropout=0, bleu=.61, chrf=78)
        (folder / "top_configs.json").write_text(json.dumps([candidate, dict(candidate, bleu=.62)]))
        with patch.object(stage2, "run_root", return_value=self.out), self.assertRaisesRegex(ValueError, "distinct"):
            stage2.build_jobs(self.cfg)

    def test_offline_snapshot_keeps_weights_and_tokenizer_together(self):
        from scripts.model.base_trainer import cached_snapshot

        # Step 1: A partial main revision cannot borrow weights from a different one.
        repo = "facebook/nllb-200-distilled-600M"
        model = self.out / "hub/models--facebook--nllb-200-distilled-600M"
        (model / "refs").mkdir(parents=True)
        (model / "refs/main").write_text("new")
        old, new = model / "snapshots/old", model / "snapshots/new"
        old.mkdir(parents=True)
        new.mkdir()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (old / name).write_text("{}")
        (new / "model.safetensors").write_text("weights")
        with self.assertRaises(FileNotFoundError):
            cached_snapshot(repo, self.out)

        # Step 2: Every shard must exist, then prefer main when it becomes complete.
        index = {"weight_map": {"a": "shard1.bin", "b": "shard2.bin"}}
        (old / "pytorch_model.bin.index.json").write_text(json.dumps(index))
        (old / "shard1.bin").write_text("one")
        (old / "shard2.bin").touch()
        with self.assertRaises(FileNotFoundError):
            cached_snapshot(repo, self.out)
        (old / "shard2.bin").write_text("two")
        self.assertEqual(cached_snapshot(repo, self.out), old)
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (new / name).write_text("{}")
        self.assertEqual(cached_snapshot(repo, self.out), new)

    def test_offline_opus_requires_both_sentencepiece_files(self):
        from scripts.model.base_trainer import cached_snapshot

        repo = registry.read_config()["opus"]["pretrained"]
        folder = self.out / "models--Helsinki-NLP--opus-mt-en-gmq/snapshots/one"
        folder.mkdir(parents=True)
        for name in ("config.json", "vocab.json", "source.spm", "pytorch_model.bin"):
            (folder / name).write_text("data")
        with self.assertRaises(FileNotFoundError):
            cached_snapshot(repo, self.out)
        (folder / "target.spm").write_text("data")
        self.assertEqual(cached_snapshot(repo, self.out), folder)

    def test_peft_schedule_is_separate_from_lora(self):
        cfg = registry.read_config()
        job = registry.diagnostic_jobs([42])[0]
        settings = diagnostic.make_train_config(cfg, self.out, job)
        options = BaseTrainer.training_args(None, settings)
        self.assertEqual(options.eval_strategy, "steps")
        self.assertEqual(options.save_strategy, "steps")
        self.assertEqual((options.eval_steps, options.save_steps), (200, 200))
        self.assertEqual(options.get_warmup_steps(1500), 100)
        self.assertEqual(settings["early_stopping_patience"], 3)
        self.assertEqual(settings["dropout"], 0.0)
        self.assertEqual(settings["validation_reference"], "raw")
        self.assertIs(settings["use_cache"], False)
        self.assertNotIn("study", settings)
        self.assertEqual(cfg["scoring"], "v2")
        self.assertEqual(self.cfg["lora"]["dropout"], 0.1)
        self.assertEqual(cfg["data"], self.cfg["data"])
        self.assertEqual(cfg["generation"], self.cfg["generation"])
        self.assertEqual(cfg["model"], self.cfg["model"])
        self.assertEqual(cfg["experiment"]["train_size"], 8000)

    def test_optional_early_stopping_threshold(self):
        cfg = registry.read_config()
        job = registry.diagnostic_jobs([42])[0]
        for threshold, expected in ((None, 0.001), (0.005, 0.005)):
            if threshold is not None:
                cfg["training"]["early_stopping_threshold"] = threshold
            settings = diagnostic.make_train_config(cfg, self.out, job)
            callback, = BaseTrainer.training_callbacks(None, settings)
            self.assertEqual(callback.early_stopping_threshold, expected)

    def test_peft_workers_share_inputs_and_save_both_test_sets(self):
        cfg = registry.read_config()
        cfg["paths"]["data_dir"] = str(self.out)
        cfg["data"] = dict(train="train.json", val="val.json", test="test.json")
        cfg["evaluation"] = dict(equinor="equinor.json", glossary="terms.json")
        cfg["experiment"]["train_size"] = 2
        inputs = {**cfg["data"], **cfg["evaluation"]}
        for key, name in inputs.items():
            rows = [{"source": key, "target": "reference"}]
            if key == "train":
                rows *= 4
            if key == "glossary":
                rows = []
            (self.out / name).write_text(json.dumps(rows))

        trainer = self.trainer
        trainer.src_lang, trainer.tgt_lang = "eng_Latn", "nob_Latn"
        evaluator = Mock()
        evaluator.evaluate_all.side_effect = lambda *args: dict(bleu=.55, chrf=72, chrf_pp=69)
        with patch.object(diagnostic, "get_trainer", return_value=trainer), \
                patch.object(diagnostic, "experiment_dir", side_effect=lambda cfg, folder, shared: self.out / folder), \
                patch.object(diagnostic, "get_logger", return_value=self.log), \
                patch("scripts.evaluation.base_evaluator.BaseEvaluator", return_value=evaluator):
            job = registry.diagnostic_jobs([42])[0]
            for folder, key in ((registry.GRID, "model"), (registry.M2M, "m2m"), (registry.OPUS, "opus")):
                diagnostic.run_job(cfg, job, folder)
                path = self.out / folder / "lora/r8_alpha16/seed_42"
                record = json.loads((path / "result.json").read_text())
                info = record["metadata"]
                self.assertEqual(info["settings"]["seed"], 42)
                self.assertEqual(set(info["data"]), set(inputs))
                self.assertEqual(info["model"]["pretrained"], cfg[key]["pretrained"])
                self.assertEqual(trainer.train.call_args.args[:2], trainer.train.call_args_list[0].args[:2])
                self.assertEqual(len(info["data"]["train"]["sha256"]), 64)
                self.assertIn("commit", info["git"])
                self.assertTrue(info["versions"]["peft"])
                self.assertEqual(record["train_size"], 2)
                self.assertEqual(record["validation"]["chrf_pp"], 76)
                self.assertEqual(record["tests"]["npd"]["chrf_pp"], 69)
                self.assertEqual(record["tests"]["equinor"]["chrf_pp"], 69)
                self.assertEqual(record["parameter_counts"]["trainable_percent"], 25)
                for split in ("npd", "equinor"):
                    self.assertTrue((path / split / "cost.json").is_file())
                    self.assertTrue((path / f"{split}_predictions.json").is_file())
                # The mock trainer does not write its cost. Supply the record for a repeat submission.
                (path / "training").mkdir()
                diagnostic.write_json(path / "training/cost.json",
                                      dict(self.cost, train_samples=2, **job["parameters"]))
                diagnostic.run_job(cfg, job, folder)
                with self.assertRaisesRegex(ValueError, "Training settings changed"):
                    changed = dict(job, parameters=dict(job["parameters"], learning_rate=.01))
                    diagnostic.run_job(cfg, changed, folder)
            train, val = trainer.train.call_args.args[:2]
            self.assertEqual([row["source"] for row in train], ["train", "train"])
            self.assertEqual([row["source"] for row in val], ["val"])
            baseline = dict(method="zero_shot", seed=42, parameters={})
            with patch.object(diagnostic, "zero_shot", return_value=(None, {"train_size": 0})):
                diagnostic.run_job(cfg, baseline, registry.BASELINES)
                path = self.out / registry.BASELINES / "zero_shot/seed_42/result.json"
                info = json.loads(path.read_text())["metadata"]
                self.assertEqual(set(info["data"]), {"test", "equinor", "glossary"})
                diagnostic.run_job(cfg, baseline, registry.BASELINES)
            self.assertEqual(trainer.train.call_count, 3)
            self.assertEqual(trainer.generate_predictions.call_count, 8)

    def test_opus_marian_lora(self):
        import torch
        from transformers import MarianConfig, MarianMTModel, MarianTokenizer
        from scripts.model.lora_trainer import LoRATrainer

        # Step 1: Prefix only English inputs, never the reference or saved source.
        cfg = registry.robustness_config(registry.read_config(), registry.OPUS)
        tokenizer = Mock(spec=MarianTokenizer, supported_language_codes=[">>nob<<"], pad_token_id=0)
        tokenizer.return_value = {"input_ids": [[4, 5, 2]]}
        with patch("scripts.model.base_trainer.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                patch("scripts.model.base_trainer.BaseEvaluator"):
            runner = LoRATrainer.from_config(cfg)
        rows = {"source": ["Oil"], "target": ["Olje"]}
        runner.tokenize(rows)
        self.assertEqual(tokenizer.call_args_list[0].args[0], [">>nob<< Oil"])
        self.assertEqual(tokenizer.call_args.kwargs["text_target"], ["Olje"])
        self.assertEqual(rows["source"], ["Oil"])

        # Step 2: Check all four projections on a tiny offline Marian model.
        config = MarianConfig(vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
                              encoder_attention_heads=2, decoder_attention_heads=2,
                              encoder_ffn_dim=32, decoder_ffn_dim=32, pad_token_id=0,
                              decoder_start_token_id=0, eos_token_id=2, forced_eos_token_id=2)
        backbone = MarianMTModel(config).requires_grad_(False)
        job = registry.diagnostic_jobs([42], ["lora"])[0]
        with patch.object(runner, "load_frozen_backbone", return_value=backbone):
            model = runner.setup_model(**job["parameters"])
        runner.configure_generation(model)
        self.assertIsNone(model.generation_config.forced_bos_token_id)
        self.assertEqual(len(model.targeted_module_names), 12)
        inputs = torch.tensor([[4, 5, 2]])
        model(input_ids=inputs, labels=inputs).loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for name, p in model.named_parameters() if "lora_B" in name))
        self.assertTrue(all("lora_" in n for n, p in model.named_parameters() if p.requires_grad))

        # Step 3: Test generation uses the same prefix as training.
        tokenizer.return_value = {"input_ids": inputs}
        tokenizer.batch_decode.return_value = ["Olje"]
        data = TranslationDataset([TranslationSample("Oil", "Olje")])
        runner.generate_predictions(model, data, diagnostic.make_train_config(cfg, self.out, job)
                                    | {"generation_max_length": 4, "generation_num_beams": 1})
        self.assertEqual(tokenizer.call_args.args[0], [">>nob<< Oil"])
        self.assertEqual(data.samples[0].source, "Oil")

    def test_paired_grid_reuses_sentences_and_matches_corpus_chrf(self):
        from sacrebleu.metrics import CHRF
        from experiments.peft import f_bootstrap as bootstrap

        # Step 1: Make identical systems on an uneven test set.
        rows = [dict(source="oil 3", prediction="olje 3", reference="olje 3"),
                dict(source="4", prediction="9", reference="4")]
        chrf = CHRF(word_order=0).corpus_score(["olje 3", "9"], [["olje 3", "4"]]).score
        grid = pd.DataFrame(registry.diagnostic_jobs([42, 123, 456], ["lora", "ia3"]))
        grid["npd_chrf"] = chrf
        chrf_pp = CHRF(word_order=2).corpus_score(["olje 3", "9"], [["olje 3", "4"]]).score
        grid["npd_chrf_pp"] = chrf_pp
        for key in registry.DOMAIN_METRICS:
            grid["npd_" + key] = .5 if key == "number_preservation" else 1.0
        best = grid.groupby("method").config_id.first().to_dict()
        args = grid, best, self.out, "npd", [("oil", "olje")], "v2", 16, 42

        # Step 2: Every paired difference must stay zero in every replicate.
        with patch.object(bootstrap, "read_json", return_value=rows) as read:
            pairs, effects = bootstrap.paired_results(*args)
            self.assertEqual(read.call_count, len(grid))
        self.assertAlmostEqual(pairs[0]["observed_a"], chrf)
        self.assertNotAlmostEqual(chrf_pp, chrf)
        self.assertEqual(pairs[1]["metric"], "chrf_pp")
        self.assertAlmostEqual(pairs[1]["observed_a"], chrf_pp)
        bootstrap.adjust_holm(pairs)
        self.assertTrue(all(row["holm_family_size"] == 6 for row in pairs))
        for pair in pairs:
            self.assertEqual((pair["ci_low"], pair["ci_high"]), (0, 0))
        for row in effects:
            for key in ("interaction", "dominance_gap", "capacity_effect", "magnitude_effect"):
                self.assertEqual((row[key], row[key + "_ci_low"], row[key + "_ci_high"]), (0, 0, 0))
        with patch.object(bootstrap, "read_json", side_effect=[rows, rows[::-1]]):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                bootstrap.paired_results(*args)

        # Step 3: Old tables are usable, but a conflicting saved score is not.
        with patch.object(bootstrap, "read_json", return_value=rows):
            legacy = grid.drop(columns="npd_chrf_pp")
            recovered, _ = bootstrap.paired_results(legacy, *args[1:])
            self.assertAlmostEqual(recovered[1]["observed_a"], chrf_pp)
            grid["npd_chrf_pp"] = chrf
            with self.assertRaisesRegex(ValueError, "disagree"):
                bootstrap.paired_results(*args)

    def test_paired_chrf_draws_keep_comet_and_document_weights_aligned(self):
        from sacrebleu.metrics import CHRF
        from experiments.peft import f_bootstrap as bootstrap

        # Step 1: Two documents of different lengths; only the second has an error.
        rows = [dict(source=str(i), prediction=p, reference=r, metadata={"en_doc_id": doc})
                for i, (p, r, doc) in enumerate([("olje", "olje", "a"), ("gass", "gass", "a"),
                                                 ("olje felt", "oljefelt", "b")])]
        chrf, pp = CHRF(word_order=0), CHRF(word_order=2)
        probabilities = [.9, .8, .4]
        counts = bootstrap.sentence_counts(rows, [], {}, "v2", pp, probabilities)
        docs = bootstrap.document_counts(rows, counts, rows)
        _, draws = bootstrap.paired_draws(docs[None], 8, np.random.default_rng(42), chrf, pp)

        # Step 2: Score each sampled corpus directly, including repeated documents.
        rng = np.random.default_rng(42)
        rng.integers(1, size=(8, 1))
        for sample, scores in zip(rng.integers(2, size=(8, 2)), draws[1:], strict=True):
            ids = [i for doc in sample for i in ([0, 1] if doc == 0 else [2])]
            preds = [rows[i]["prediction"] for i in ids]
            refs = [[rows[i]["reference"] for i in ids]]
            self.assertAlmostEqual(scores[0], chrf.corpus_score(preds, refs).score)
            self.assertAlmostEqual(scores[1], pp.corpus_score(preds, refs).score)
            self.assertAlmostEqual(scores[-1], np.mean([probabilities[i] for i in ids]))

    def test_ia3_grid_scales_only_selected_modules(self):
        import torch
        from transformers import M2M100Config, M2M100ForConditionalGeneration
        from scripts.model.ia3_trainer import IA3Trainer

        # Step 1: Use the two module choices from the real grid on a tiny backbone.
        config = M2M100Config(vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
                              encoder_attention_heads=2, decoder_attention_heads=2,
                              encoder_ffn_dim=32, decoder_ffn_dim=32)
        runner = IA3Trainer.__new__(IA3Trainer)
        for job in registry.diagnostic_jobs([42], ["ia3"])[::2]:
            backbone = M2M100ForConditionalGeneration(config).requires_grad_(False)
            with patch.object(runner, "load_frozen_backbone", return_value=backbone):
                model = runner.setup_model(**job["parameters"])

            # Step 2: Only IA3 vectors should receive gradients.
            tokens = torch.tensor([[4, 5, 2]])
            # Disable LayerDrop on the only layer; eval still tracks gradients.
            model.eval()(input_ids=tokens, labels=tokens).loss.backward()
            updated = [name for name, p in model.named_parameters() if p.grad is not None]
            self.assertTrue(updated and all("ia3_" in name for name in updated))
            self.assertEqual(any("fc2" in name for name in updated), job["capacity_level"] == "high")

    def test_bitfit_bias_scopes(self):
        from transformers import M2M100Config, M2M100ForConditionalGeneration
        from scripts.model.full_trainer import BitFitTrainer

        config = M2M100Config(vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
                              encoder_attention_heads=2, decoder_attention_heads=2)
        runner = BitFitTrainer.__new__(BitFitTrainer)
        runner.model_name = "tiny"
        for scope in ("attention", "all"):
            model = M2M100ForConditionalGeneration(config)
            with patch("scripts.model.full_trainer.AutoModelForSeq2SeqLM.from_pretrained", return_value=model):
                runner.setup_model(bias_scope=scope)
            names = [name for name, p in model.named_parameters() if p.requires_grad]
            self.assertTrue(all(name.endswith(".bias") for name in names))
            self.assertIn("model.decoder.layers.0.encoder_attn.q_proj.bias", names)
            self.assertEqual("model.encoder.layers.0.fc1.bias" in names, scope == "all")
            self.assertEqual("model.encoder.layers.0.self_attn_layer_norm.bias" in names, scope == "all")
            if scope == "attention":
                self.assertEqual(len(names), 12)
            else:
                self.assertEqual(names, [n for n, _ in model.named_parameters() if n.endswith(".bias")])

    def test_nllb_adapter_update_and_reload(self):
        import torch
        from transformers import M2M100Config, M2M100ForConditionalGeneration
        from scripts.model.adapter_trainer import AdapterTrainer, NllbAdapterModel

        # Step 1: New bottlenecks must initially preserve the frozen translation model.
        config = M2M100Config(vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
                              encoder_attention_heads=2, decoder_attention_heads=2,
                              encoder_ffn_dim=32, decoder_ffn_dim=32)
        backbone = M2M100ForConditionalGeneration(config).eval()
        inputs = dict(input_ids=torch.tensor([[4, 5, 2]]), labels=torch.tensor([[6, 7, 2]]))
        original = backbone(**inputs).logits.detach()
        backbone.save_pretrained(self.out / "base")
        runner = AdapterTrainer.__new__(AdapterTrainer)
        runner.model_name = str(self.out / "base")
        model = runner.setup_model(reduction_factor=8).cpu().eval()
        torch.testing.assert_close(model(**inputs).logits, original)

        # Step 2: Update both stacks, then reload without the original trainer.
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.requires_grad, ".adapter." in name)
        model(**inputs).loss.backward()
        for stack in (model.model.encoder, model.model.decoder):
            self.assertGreater(stack.layers[0].adapter[-1].bias.grad.abs().sum().item(), 0)
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        updated = model(**inputs).logits
        model.save_pretrained(self.out / "trained")
        restored = NllbAdapterModel.from_pretrained(self.out / "trained").eval()
        torch.testing.assert_close(restored(**inputs).logits, updated)
        self.assertFalse(torch.allclose(updated, original))
        self.assertEqual(restored.generate(inputs["input_ids"], max_new_tokens=2, forced_bos_token_id=5)[0, 1], 5)

    def test_prefix_cache_on_tiny_translation_model(self):
        import torch
        from transformers import M2M100Config, M2M100ForConditionalGeneration
        from scripts.model.prefix_trainer import PrefixTrainer

        # Use the NLLB architecture with random CPU weights and no network access.
        config = M2M100Config(
            vocab_size=40, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2,
            encoder_ffn_dim=32, decoder_ffn_dim=32,
        )
        trainer = PrefixTrainer.__new__(PrefixTrainer)
        trainer.model_name = "tiny"
        backbone = M2M100ForConditionalGeneration(config)
        with patch("scripts.model.base_trainer.AutoModelForSeq2SeqLM.from_pretrained", return_value=backbone):
            model = trainer.setup_model(num_virtual_tokens=10)
        self.assertFalse(any(p.requires_grad for p in backbone.parameters()))
        tokens = torch.tensor([[4, 5, 6, 2]])
        inputs = dict(input_ids=tokens, attention_mask=torch.ones_like(tokens))
        loss = model.eval()(**inputs, labels=tokens).loss
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
        generated = model.eval().generate(**inputs, max_new_tokens=3, num_beams=2)
        self.assertGreater(generated.shape[1], 1)

    def test_incompatible_prefix_cache_stops_before_loading_weights(self):
        from scripts.model.prefix_trainer import PrefixTrainer

        trainer = PrefixTrainer.__new__(PrefixTrainer)
        with patch("peft.__version__", "0.17.1"), patch("transformers.__version__", "4.57.3"), \
                patch.object(trainer, "load_frozen_backbone") as load:
            with self.assertRaisesRegex(RuntimeError, "Environment.yml"):
                trainer.setup_model()
            load.assert_not_called()

    def test_prefix_restores_best_checkpoint_before_generation(self):
        import torch
        from tokenizers import Tokenizer, models
        from transformers import M2M100Config, M2M100ForConditionalGeneration, PreTrainedTokenizerFast
        from scripts.model.prefix_trainer import PrefixTrainer

        # Step 1: Use the real Trainer with a tiny local backbone and tokenizer.
        vocab = {"<pad>": 0, "<unk>": 1, "</s>": 2, "en": 3, "no": 4, "oil": 5, "olje": 6}
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="<unk>")),
            pad_token="<pad>", unk_token="<unk>", eos_token="</s>",
            model_input_names=["input_ids", "attention_mask"],
        )
        config = M2M100Config(
            vocab_size=len(vocab), d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
            decoder_ffn_dim=32, pad_token_id=0, eos_token_id=2, decoder_start_token_id=2,
            encoder_layerdrop=0., decoder_layerdrop=0.,
        )
        torch.manual_seed(42)
        backbone = M2M100ForConditionalGeneration(config)
        runner = PrefixTrainer.__new__(PrefixTrainer)
        runner.src_lang, runner.tgt_lang, runner.tokenizer = "en", "no", tokenizer
        runner.load_frozen_backbone = lambda: backbone.requires_grad_(False)
        settings = dict(
            output_dir=str(self.out / "prefix"), seed=42, num_virtual_tokens=10,
            epochs=1, batch_size=1, gradient_accumulation_steps=1, learning_rate=.01,
            eval_strategy="steps", save_strategy="steps", eval_steps=1, save_steps=1,
            fp16=False, use_cache=False, max_length=8, generation_max_length=5,
            generation_num_beams=2, save_final_model=True,
        )

        # Step 2: Make step 1 win. Record actual prefix weights at each validation.
        model = runner.setup_model(num_virtual_tokens=10)
        weights = []

        def score(_):
            weights.append(model.prompt_encoder["default"].embedding.weight.detach().clone())
            return dict(bleu=.2 if len(weights) == 2 else .6, chrf=70., chrf_pp=68.)

        runner.setup_model = Mock(return_value=model)
        runner.compute_metrics = score
        rows = [dict(source="oil", target="olje")]
        result = runner.train(rows * 2, rows, settings)

        # Step 3: The post-training evaluation and translation must use the winner.
        self.assertEqual(Path(result["trainer"].state.best_model_checkpoint).name, "checkpoint-1")
        self.assertEqual(len(weights), 3)
        self.assertFalse(torch.equal(weights[0], weights[1]))
        torch.testing.assert_close(weights[2], weights[0])
        self.assertTrue((Path(result["final_model_path"]) / "adapter_config.json").is_file())
        test = TranslationDataset([TranslationSample("oil", "olje")], "en", "no")
        self.assertEqual(len(runner.generate_predictions(result["model"], test, settings)), 1)

    def test_legacy_peft_uses_decoded_labels_and_m2m_language_ids(self):
        runner = Mock(validation_references=None, tgt_lang="no", source_prefix="")
        runner.tokenizer.get_lang_id.return_value = 57
        self.assertEqual(BaseTrainer.forced_bos_token_id(runner), 57)
        runner.tokenizer.pad_token_id = 1
        runner.tokenizer.batch_decode.side_effect = [["translation"], ["reference"]]
        runner.evaluator.compute_bleu.return_value = {"bleu": .5}
        runner.evaluator.compute_chrf.return_value = {"chrf": 70, "chrf_pp": 66}
        scores = BaseTrainer.compute_metrics(runner, (np.array([[2, 1]]), np.array([[3, -100]])))
        self.assertEqual(scores, {"bleu": .5, "chrf": 70, "chrf_pp": 66})
        runner.evaluator.compute_bleu.assert_called_once_with(["translation"], ["reference"])

    def test_fixed_search_subset_and_size_limits(self):
        del self.cfg["data"]["test"]
        manager = DataManager(self.cfg)
        train, val = manager.load_train_val()
        self.assertIs(train.subset(len(train)), train)
        for size in (0, -1, len(train) + 1):
            with self.assertRaises(ValueError):
                train.subset(size)
        with self.assertRaises(ValueError):
            manager.load_train_val(len(train) + 1)
        subset, validation = manager.search_data(100, self.log)
        self.assertEqual(subset, train.subset(100, self.cfg["project"]["seed"]).to_list())
        self.assertEqual(validation, val.to_list())

    def test_peft_subset_seed_override_and_generation_mode(self):
        cfg = registry.read_config()
        manager = DataManager(cfg)
        train, _ = manager.load_train_val()
        for seed in (None, 0, 123):
            sampled, _ = manager.load_train_val(20, seed=seed)
            expected = cfg["project"]["seed"] if seed is None else seed
            self.assertEqual(sampled.samples, train.subset(20, expected).samples)
        model = Mock()
        model.parameters.return_value = iter([Mock(device="cpu")])
        self.assertEqual(BaseTrainer.generate_predictions(Mock(), model, [], {}), [])
        model.eval.assert_called_once()

    def test_existing_later_job_stops_the_whole_batch(self):
        existing = self.out / "r16_a64_d0.0"
        existing.mkdir()
        with patch.object(DataManager, "search_data") as load:
            with self.assertRaises(FileExistsError):
                grid.train_and_evaluate(self.cfg, [(8, 64, 0.0), (16, 64, 0.0)], self.out, self.log)
            load.assert_not_called()

    def test_legacy_time_is_not_used_as_pre_export_time(self):
        row = dict(method="ft", data_size=100, test_bleu=.6, test_chrf=78, training_time_seconds=9)
        compare.summarize_results([row, dict(row, train_validation_seconds=5)], self.out, self.log)
        summary = pd.read_csv(self.out / "summary.csv")
        self.assertEqual(summary.loc[0, "time_mean"], 9)
        self.assertTrue(pd.isna(summary.loc[0, "train_validation_seconds_mean"]))

    def test_validation_uses_original_references(self):
        runner = Mock()
        runner.validation_references = ["full reference including the end"]
        runner.tokenizer.pad_token_id = 1
        runner.tokenizer.batch_decode.return_value = ["prediction"]
        runner.evaluator.evaluate_all.return_value = dict(bleu=.61, chrf=78, chrf_pp=76)
        BaseTrainer.compute_metrics(runner, (np.array([[12, -100]]), np.array([[3]])))
        runner.evaluator.evaluate_all.assert_called_once_with([], ["prediction"], runner.validation_references)
        runner.tokenizer.batch_decode.assert_called_once()
        np.testing.assert_array_equal(runner.tokenizer.batch_decode.call_args.args[0], [[12, 1]])

    def test_scaling_does_not_read_test(self):
        del self.cfg["data"]["test"]
        train, val = DataManager(self.cfg).load_train_val()
        jobs = [(100, 42), (500, 123)]
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            scaling.train_and_evaluate(self.cfg, jobs, self.out, self.log)
            self.assert_cost_logs(training=2)
            self.trainer.generate_predictions.assert_not_called()
            # An existing later job must stop the batch before the first training call.
            with self.assertRaises(FileExistsError):
                scaling.train_and_evaluate(self.cfg, [(100, 456), jobs[1]], self.out, self.log)
        calls = self.trainer.train.call_args_list
        for (size, seed), call in zip(jobs, calls, strict=True):
            train_data, val_data, settings = call.args
            self.assertEqual(train_data, train.subset(size, seed=seed).to_list())
            self.assertEqual(val_data, val.to_list())
            self.assertEqual(settings["seed"], seed)
            for key, value in self.cfg["lora"].items():
                self.assertEqual(settings[key], value)
            path = self.out / f"size_{size}/seed_{seed}/metrics.json"
            row = json.loads(path.read_text())
            self.assertEqual((row["data_size"], row["seed"]), (size, seed))
            self.assertEqual(row["val_chrf_pp"], 76)
            self.assertFalse(any(key.startswith("test_") for key in row))
        cfg = self.trainer.train.call_args.args[-1]
        cfg["fp16"] = False
        options = BaseTrainer.training_args(None, cfg)
        self.assertEqual(options.eval_strategy, "epoch")
        self.assertEqual(options.save_strategy, "epoch")
        self.assertEqual(options.get_warmup_steps(21), 3)

    def test_grid_reuses_the_subset_and_keeps_per_job_metrics(self):
        # Step 1: Run two configurations without a test split.
        del self.cfg["data"]["test"]
        self.cfg["project"]["seed"] = 123
        self.cfg["experiment"]["gridsearch"]["train_size"] = 100
        jobs = [(8, 64, 0.0), (16, 32, 0.2)]
        raw = self.out / "raw_runs"
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer) as trainer, \
                patch.object(grid, "time") as clock:
            clock.time.side_effect = [10, 17, 20, 29]
            grid.train_and_evaluate(self.cfg, jobs, raw, self.log)
        self.assertEqual(trainer.call_count, 2)
        self.assert_cost_logs(training=2)
        self.trainer.generate_predictions.assert_not_called()

        # Step 2: Only the LoRA combination and output directory may vary.
        train, val = DataManager(self.cfg).load_train_val()
        calls = self.trainer.train.call_args_list
        self.assertEqual(calls[0].args[0], train.subset(100, seed=123).to_list())
        self.assertEqual(calls[0].args[1], val.to_list())
        for (r, alpha, dropout), call, seconds in zip(jobs, calls, [7, 9], strict=True):
            train_data, val_data, settings = call.args
            self.assertIs(train_data, calls[0].args[0])
            self.assertIs(val_data, calls[0].args[1])
            self.assertEqual(settings["seed"], 123)
            self.assertEqual(settings["warmup_ratio"], self.cfg["training"]["warmup_ratio"])
            self.assertEqual(settings["generation_num_beams"], self.cfg["generation"]["num_beams"])
            self.assertEqual(settings["target_modules"], self.cfg["lora"]["target_modules"])
            config = dict(r=r, alpha=alpha, dropout=dropout)
            self.assertEqual({key: settings[key] for key in config}, config)
            folder = raw / f"r{r}_a{alpha}_d{dropout}"
            self.assertEqual(settings["output_dir"], str(folder / "training"))
            metrics = json.loads((folder / "metrics.json").read_text())
            self.assertEqual(metrics, dict(config=config, val_metrics=dict(bleu=.61, chrf=78, chrf_pp=76, loss=.7),
                                           training_time=seconds))

        # Step 3: Preserve full training-call times in the summary, separate from cost.json.
        grid.summarize_results(self.out, jobs, None, self.log)
        rows = json.loads((self.out / "summaries/results.json").read_text())
        self.assertEqual({row["r"]: row["training_time_seconds"] for row in rows}, {8: 7, 16: 9})
        self.assertEqual([row["val_chrf_pp"] for row in rows], [76, 76])
        self.assertTrue(pd.read_csv(self.out / "summaries/results.csv").val_chrf_pp.eq(76).all())

    def test_grid_failures_propagate(self):
        self.trainer.train.side_effect = RuntimeError("interrupted")
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                grid.train_and_evaluate(self.cfg, [(8, 64, 0.0), (16, 64, 0.0)], self.out, self.log)
        self.trainer.train.assert_called_once()
        self.assertFalse(list(self.out.rglob("metrics.json")))

    @patch.object(DataManager, "search_data", return_value=([], []))
    def test_stage2_stops_on_failure_and_preserves_previous_seed(self, search):
        self.cfg["experiment"]["seeds"] = [42, 123, 456]
        candidate = dict(r=8, alpha=64, dropout=0, bleu=.6)
        jobs = [(0, candidate, i, seed) for i, seed in enumerate(self.cfg["experiment"]["seeds"])]
        args = (self.cfg, jobs, self.out, self.log)
        success = self.trainer.train.return_value
        self.trainer.train.side_effect = [success, RuntimeError("interrupted")]
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                stage2.train_and_evaluate(*args)
            search.assert_called_once_with(self.cfg["experiment"]["stage2"]["train_size"], self.log)
            first = self.out / "config_0_run_0" / "metrics.json"
            original = first.read_bytes()
            self.assertEqual(json.loads(original)["seed"], 42)
            self.assertFalse((self.out / "config_0_run_2").exists())
            with self.assertRaises(FileExistsError):
                stage2.train_and_evaluate(*args)
            self.assertEqual(first.read_bytes(), original)
        self.assertEqual(self.trainer.train.call_count, 2)
        self.assert_cost_logs()

    @patch.object(DataManager, "search_data", return_value=([], []))
    def test_stage2_resume_reuses_only_verified_seeds(self, search):
        self.cfg["experiment"]["seeds"] = [42, 123]
        candidate = dict(r=8, alpha=64, dropout=0, bleu=.6, chrf=76)
        jobs = [(0, candidate, 0, 42), (0, candidate, 1, 123)]
        first = self.out / "config_0_run_0"
        training = first / "training"
        model = training / "final_model"
        model.mkdir(parents=True)
        (model / "adapter_config.json").write_text("{}")
        (model / "adapter_model.safetensors").write_bytes(b"mock weights")
        cost = dict(self.cost, r=8, alpha=64, dropout=0, val_bleu=.62, val_chrf=79)
        (training / "cost.json").write_text(json.dumps(cost))
        record = dict(config=candidate, seed=42, run=0, training_time=7,
                      val_metrics=dict(bleu=.62, chrf=79, loss=.7))
        (first / "metrics.json").write_text(json.dumps(record))
        interrupted = self.out / "config_0_run_1"
        interrupted.mkdir()
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            rows = stage2.train_and_evaluate(self.cfg, jobs, self.out, self.log, resume=True)
            search.assert_called_once()
            self.trainer.train.assert_called_once()
            settings = self.trainer.train.call_args.args[2]
            self.assertEqual(settings["seed"], 123)
            self.assertEqual(settings["generation_num_beams"], self.cfg["generation"]["num_beams"])
            self.assertEqual(settings["warmup_ratio"], self.cfg["training"]["warmup_ratio"])
            self.assertEqual([r["val_bleu"] for r in rows], [.62, .61])
            self.assertEqual(rows[0]["training_time"], record["training_time"])
            self.assertEqual(rows[0]["model_path"], str(model))
            self.assertEqual(json.loads((first / "metrics.json").read_text()), record)
            self.assertFalse((interrupted / "metrics.json").exists())
            self.assertTrue((self.out / "config_0_run_1_retry_1/metrics.json").is_file())
            for job in [(0, dict(candidate, r=16), 0, 42), (0, candidate, 0, 456)]:
                with self.assertRaises(ValueError):
                    stage2.train_and_evaluate(self.cfg, [job], self.out, self.log, resume=True)
            (training / "cost.json").write_text(json.dumps(dict(cost, val_bleu=.5)))
            with self.assertRaisesRegex(ValueError, "disagree"):
                stage2.train_and_evaluate(self.cfg, jobs, self.out, self.log, resume=True)

    def test_stage2_resume_requires_usable_adapter_weights(self):
        candidate = dict(r=16, alpha=64, dropout=0, bleu=.61, chrf=78)
        folder = self.out / "config_0_run_0"
        model = folder / "training/final_model"
        model.mkdir(parents=True)
        args = (folder, candidate, 0, 42)
        self.assertIsNone(stage2.check_saved_result(*args))
        record = dict(config=candidate, seed=42, run=0, training_time=7,
                      val_metrics=dict(bleu=.62, chrf=79, loss=.7))
        path = folder / "metrics.json"
        path.write_text(json.dumps(dict(record, failed=True)))
        self.assertIsNone(stage2.check_saved_result(*args))

        path.write_text(json.dumps(record))
        cost = dict(self.cost, r=16, alpha=64, dropout=0, val_bleu=.62, val_chrf=79)
        (folder / "training/cost.json").write_text(json.dumps(cost))
        (model / "adapter_config.json").write_text("{}")
        (model / "adapter_model.safetensors").touch()
        with self.assertRaisesRegex(ValueError, "Incomplete Stage 2 export"):
            stage2.check_saved_result(*args)
        (model / "adapter_model.bin").write_bytes(b"mock weights")
        self.assertEqual(stage2.check_saved_result(*args), record)

    def test_pruning_and_trial_export(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("Requires optuna from Environment.yml")

        def simulate(train, val, cfg, *, logger):
            self.assertIs(logger, self.log)
            cfg["fp16"] = False
            args = BaseTrainer.training_args(None, cfg)
            self.assertEqual((args.eval_strategy, args.eval_steps), ("steps", 40))
            self.assertEqual(args.save_strategy, "no")
            self.assertFalse(args.load_best_model_at_end)
            self.assertFalse(cfg["save_final_model"])
            callback = cfg["pruning_callback"]
            score = .8 if callback.trial.number == 0 else .2
            state = SimpleNamespace(global_step=args.eval_steps, max_steps=125)
            callback.on_evaluate(args, state, None, metrics={"eval_bleu": score})
            state.global_step = state.max_steps
            callback.on_evaluate(args, state, None, metrics={"eval_bleu": .1})
            return dict(bleu=score, chrf=75, chrf_pp=73, loss=.8, cost=self.cost)

        self.cfg["experiment"]["num_trials"] = 2
        self.trainer.train.side_effect = simulate
        folder = self.out / "exp3_optuna_stage1"
        study = stage1.build_jobs(self.cfg)
        with (patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer),
              patch.object(DataManager, "search_data", return_value=([], [])) as search):
            stage1.train_and_evaluate(self.cfg, study, folder, self.log)
            search.assert_called_once_with(self.cfg["experiment"]["stage1"]["train_size"], self.log)
        self.assertEqual(study.trials[0].intermediate_values, {40: .8})
        self.assertEqual(study.trials[1].state, optuna.trial.TrialState.PRUNED)
        self.assert_cost_logs()
        stage1.summarize_results(study, folder, self.log, 5)
        self.assertIn("chrf", (folder / "results.csv").read_text().splitlines()[0].split(","))
        candidates = json.loads((folder / "top_configs.json").read_text())
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["trials"], [0])
        self.assertEqual(candidates[0]["chrf_pp"], 73)
        self.assertEqual(pd.read_csv(folder / "results.csv").chrf_pp.dropna().tolist(), [73])
        with patch.object(stage2, "run_root", return_value=self.out):
            jobs = stage2.build_jobs(self.cfg)
        self.assertEqual(jobs, [(0, candidates[0], i, seed) for i, seed in enumerate(self.cfg["experiment"]["seeds"])])

    def test_optuna_stops_on_failure_without_publishing_candidates(self):
        try:
            import optuna  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("Requires optuna from Environment.yml")

        self.cfg["experiment"]["num_trials"] = 2
        self.trainer.train.side_effect = [self.trainer.train.return_value, RuntimeError("interrupted")]
        with (patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer),
              patch.object(DataManager, "search_data", return_value=([], []))):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                stage1.train_and_evaluate(self.cfg, stage1.build_jobs(self.cfg), self.out, self.log)
        self.assertTrue((self.out / "trial_0/result.json").is_file())
        self.assertFalse((self.out / "top_configs.json").exists())

    def test_incomplete_stage2_keeps_report_but_no_winner(self):
        rows = [dict(config_id=0, seed=42, val_bleu=.61, val_chrf=78, val_loss=.7),
                dict(config_id=0, seed=123, failed=True)]
        with self.assertRaises(ValueError):
            stage2.summarize_results(rows, self.out, self.log, [42, 123], 1)
        self.assertTrue((self.out / "summary.csv").exists())
        self.assertFalse((self.out / "best_config.json").exists())

    def test_stage2_winner_and_final_override(self):
        folder = self.out / "exp4_optuna_stage2"
        folder.mkdir()
        with patch.object(final, "run_root", return_value=self.out):
            with self.assertRaises(FileNotFoundError):
                final.load_lora(self.cfg)
            rows = [dict(config_id=i, r=r, alpha=64, dropout=0, seed=s, val_bleu=b,
                         val_chrf=78, val_chrf_pp=90 - i, val_loss=.7, training_time=1, model_path="")
                    for i, (r, b) in enumerate([(8, .61001), (16, .61002)]) for s in (42, 123)]
            stage2.summarize_results(rows, folder, self.log, [42, 123], 2)
            self.assertEqual(pd.read_csv(folder / "summary.csv").val_chrf_pp_mean.tolist(), [90, 89])
            self.assertEqual(final.load_lora(self.cfg), dict(r=16, alpha=64, dropout=0))
            self.assertEqual(final.load_lora(self.cfg, 32, 32, .1), dict(r=32, alpha=32, dropout=.1))
            for params in [(8,), (0, 64, 0), (8, 64, 1)]:
                with self.subTest(params=params), self.assertRaises(ValueError):
                    final.load_lora(self.cfg, *params)

    def test_final_main_uses_one_winner_and_one_dataset_for_all_seeds(self):
        stage = self.out / "exp4_optuna_stage2"
        stage.mkdir()
        lora = dict(r=8, alpha=64, dropout=0)
        (stage / "best_config.json").write_text(json.dumps(dict(lora, val_bleu_mean=.61)))
        ds = TranslationDataset([TranslationSample("source", "ref")])
        seeds = self.cfg["experiment"]["seeds"] = [456, 42, 123]
        with (patch("sys.argv", ["d_final_eval.py"]),
              patch.object(final, "read_config", return_value=self.cfg),
              patch.object(final, "run_root", return_value=self.out),
              patch.object(final, "prepare_report", return_value=self.out),
              patch.object(final, "get_logger", return_value=self.log),
              patch.object(DataManager, "load_splits", return_value=(ds, ds, ds)) as load,
              patch.object(final, "BaseEvaluator") as evaluator,
              patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer) as trainer):
            evaluator.return_value.evaluate_all.return_value = dict(bleu=.62, chrf=79, chrf_pp=74, comet=.8)
            final.main()

        load.assert_called_once_with(include_test=True)
        evaluator.assert_called_once_with(use_comet=True)
        self.assertEqual(trainer.call_count, len(seeds))
        settings = [call.args[2] for call in self.trainer.train.call_args_list]
        self.assertEqual([s["seed"] for s in settings], seeds)
        for s in settings:
            self.assertEqual({key: s[key] for key in lora}, lora)
        rows = json.loads((self.out / "all_results.json").read_text())
        self.assertEqual([row["seed"] for row in rows], seeds)
        for row in rows:
            folder = self.out / f"seed_{row['seed']}"
            self.assertEqual(json.loads((folder / "results.json").read_text()), row)
            cost = json.loads((folder / "evaluation/cost.json").read_text())
            self.assertEqual(cost["scope"], "test_generation_metrics_and_prediction_save")
            self.assertEqual(cost["test_comet"], .8)
            self.assertEqual((row["val_chrf_pp"], row["test_chrf_pp"], cost["test_chrf_pp"]), (76, 74, 74))
        self.assert_cost_logs(training=3, evaluation=3)

    def test_missing_comet_does_not_discard_predictions(self):
        evaluator = Mock()
        evaluator.evaluate_all.return_value = dict(bleu=.62, chrf=79, chrf_pp=74, comet=None)
        ds = TranslationDataset([TranslationSample("s", "r")])
        data = (ds.to_list(), ds.to_list(), ds, final.get_texts(ds))
        lora = final.load_lora(self.cfg, 8, 64, 0)
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            row = final.train_and_evaluate(self.cfg, lora, 42, data, evaluator, self.out, self.log)
        settings = self.trainer.train.call_args.args[2]
        self.assertEqual(settings["seed"], 42)
        self.assertEqual(settings["save_total_limit"], 2)
        self.assertEqual(settings["generation_num_beams"], self.cfg["generation"]["num_beams"])
        self.assertEqual(settings["warmup_ratio"], self.cfg["training"]["warmup_ratio"])
        evaluator.evaluate_all.assert_called_once_with(["s"], ["prediction"], ["r"])
        self.assertEqual(row["test_bleu"], .62)
        self.assert_cost_logs(evaluation=1)
        self.assertIsNone(row["test_comet"])
        predictions = json.loads((self.out / "seed_42/test_predictions.json").read_text())
        self.assertEqual(predictions, [dict(source="s", prediction="prediction", reference="r")])
        cost = json.loads((self.out / "seed_42/evaluation/cost.json").read_text())
        self.assertFalse(cost["use_comet"])
        self.assertEqual(cost["test_bleu"], .62)

    def test_method_comparison(self):
        self.cfg["experiment"]["seeds"] = [42]
        train = TranslationDataset([TranslationSample(str(i), str(i)) for i in range(1001)])
        ds = TranslationDataset([TranslationSample("s", "t")])
        raw = self.out / "exp6_method_comparison/raw_runs"
        with (patch("sys.argv", ["compare", "--method", "all"]),
              patch.object(compare, "run_root", return_value=self.out),
              patch.object(compare, "read_config", return_value=self.cfg),
              patch.object(compare, "prepare_report", return_value=self.out),
              patch.object(compare, "get_logger", return_value=self.log),
              patch.object(DataManager, "load_splits", return_value=(train, ds, ds)) as load,
              patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer) as lora,
              patch("scripts.model.full_trainer.FullTrainer.from_config", return_value=self.trainer) as ft,
              patch.object(compare, "BaseEvaluator") as create):
            create.return_value.evaluate_all.return_value = dict(bleu=.6, chrf=77, chrf_pp=71)
            compare.main()
        load.assert_called_once_with(include_test=True)
        create.assert_called_once_with(use_comet=False)
        self.assertEqual((lora.call_count, ft.call_count), (2, 2))
        calls = self.trainer.train.call_args_list
        self.assertEqual([len(c.args[0]) for c in calls], [1000, 1001, 1000, 1001])
        for left, right in zip(calls[:2], calls[2:], strict=True):
            self.assertEqual(left.args[:2], right.args[:2])
            self.assertEqual(left.args[2]["seed"], right.args[2]["seed"])

        rows = json.loads((self.out / "comparison_results.json").read_text())
        self.assertEqual([r["method"] for r in rows], ["lora", "lora", "ft", "ft"])
        self.assertEqual(rows[0]["lora"], self.cfg["lora"])
        self.assertIsNone(rows[2]["lora"])
        self.assert_cost_logs(training=4, evaluation=4)
        self.assertCountEqual(compare.load_paired_results(raw, [42]), rows)
        summary = pd.read_csv(self.out / "summary.csv")
        self.assertEqual(summary["train_validation_seconds_mean"].tolist(), [5] * 4)
        self.assertEqual(summary["test_chrf_pp_mean"].tolist(), [71] * 4)
        self.assertTrue(summary["test_chrf_pp_std"].isna().all())
        self.assertIn("time_mean", summary)
        for folder in compare.build_jobs(1001, [42]).values():
            cost = json.loads((raw / folder / "evaluation/cost.json").read_text())
            self.assertEqual(cost["scope"], "test_generation_and_metrics")
            self.assertFalse(cost["use_comet"])
            self.assertEqual(cost["test_bleu"], .6)

    def mock_training_export(self, train, val, settings):
        """Create the same small completion records as the trainer, without weights."""
        folder = Path(settings["output_dir"])
        folder.mkdir(parents=True)
        cost = dict(self.cost, train_samples=len(train), validation_samples=len(val),
                    final_export=settings["save_final_model"], val_bleu=.61, val_chrf=78, val_chrf_pp=76, gpu_name=None)
        for key in ("seed", "fp16", "learning_rate", "r", "alpha", "dropout", "target_modules"):
            if key in settings:
                cost[key] = settings[key]
        (folder / "cost.json").write_text(json.dumps(cost))
        if cost["final_export"]:
            model = folder / "final_model"
            model.mkdir()
            (model / "adapter_config.json").write_text("{}")
            (model / "adapter_model.bin").write_bytes(b"mock weights")
        return dict(self.trainer.train.return_value, cost=cost)

    def test_final_resume_checks_predictions_and_allows_missing_comet(self):
        ds = TranslationDataset([TranslationSample("source", "ref")])
        data = (ds.to_list(), ds.to_list(), ds, final.get_texts(ds))
        evaluator = Mock()
        evaluator.evaluate_all.return_value = dict(bleu=.62, chrf=79, chrf_pp=74, comet=None)
        self.trainer.train.side_effect = self.mock_training_export
        lora = final.load_lora(self.cfg, 8, 64, 0)
        args = (self.cfg, lora, 42, data, evaluator, self.out, self.log)
        interrupted = self.out / "seed_42"
        interrupted.mkdir()
        (interrupted / "test_predictions.json").write_text("partial")
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            row = final.train_and_evaluate(*args, resume=True)
            self.assertEqual(final.train_and_evaluate(*args, resume=True), row)
            with self.assertRaises(ValueError):
                final.train_and_evaluate(self.cfg, dict(lora, r=16), 42, data, evaluator,
                                         self.out, self.log, resume=True)
            self.assertEqual((interrupted / "test_predictions.json").read_text(), "partial")
            retry = self.out / "seed_42_retry_1"
            saved = retry / "results.json"
            saved.write_text(json.dumps(dict(row, comet_status="ok")))
            with self.assertRaisesRegex(ValueError, "COMET"):
                final.train_and_evaluate(*args, resume=True)
            saved.write_text(json.dumps(row))
            predictions = retry / "test_predictions.json"
            predictions.write_text(json.dumps([dict(source="wrong", prediction="text", reference="ref")]))
            with self.assertRaisesRegex(ValueError, "test split"):
                final.train_and_evaluate(*args, resume=True)
            predictions.write_text("[]")
            with self.assertRaises(ValueError):
                final.train_and_evaluate(*args, resume=True)
        self.trainer.train.assert_called_once()

    def test_final_log_counts_only_available_scores(self):
        row = dict(seed=42, test_bleu=.6, test_chrf=78, test_comet=None)
        for n in range(3):
            folder = self.out / str(n)
            folder.mkdir()
            rows = [dict(row, seed=i, test_comet=.8 if i < n else None) for i in range(3)]
            final.summarize_results(rows, folder, self.log)
            calls = [c.args for c in self.log.info.call_args_list if "COMET:" in c.args]
            message = calls[-1][0] % calls[-1][1:]
            self.assertIn(f"(n={n})", message)
            self.assertNotIn("nan", message)
            self.assertEqual(json.loads((folder / "all_results.json").read_text()), rows)

    def test_comparison_resume_preserves_partial_ft_and_pairs_once(self):
        import importlib
        report = importlib.import_module("analysis.lora.06_quality_cost")
        ds = TranslationDataset([TranslationSample("source", "ref")])
        raw = self.out / "exp6_method_comparison/raw_runs"
        evaluator = Mock()
        evaluator.evaluate_all.return_value = dict(bleu=.6, chrf=77, chrf_pp=71)
        self.trainer.train.side_effect = self.mock_training_export
        data = (ds, ds.to_list(), ds)
        lora, ft = [(self.cfg, job, data, evaluator, raw / folder, self.log)
                    for job, folder in compare.build_jobs(len(ds), [42]).items()]
        with (patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer),
              patch("scripts.model.full_trainer.FullTrainer.from_config", return_value=self.trainer)):
            row = compare.train_and_evaluate(*lora)
            path = raw / "lora/sizefull_seed42/metrics.json"
            original = path.read_bytes()
            with patch.object(compare, "write_json", side_effect=RuntimeError("stopped")):
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    compare.train_and_evaluate(*ft)
            self.assertEqual(compare.train_and_evaluate(*lora, resume=True), row)
            retried = compare.train_and_evaluate(*ft, resume=True)
            self.assertEqual(compare.train_and_evaluate(*ft, resume=True), retried)
            self.assertEqual(self.trainer.train.call_count, 3)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse((raw / "ft/sizefull_seed42/metrics.json").exists())
            self.assertTrue((raw / "ft/sizefull_seed42_retry_1/metrics.json").is_file())
            self.assertCountEqual(compare.load_paired_results(raw, [42]), [row, retried])
            costs = report.collect(self.out)
            self.assertEqual(sum(r["status"] == "retried" for r in costs), 1)
            self.assertEqual(len(list(report.comparison(costs))), 2)
            for change, error in [
                (dict(val_bleu=.5), "disagree"),
                (dict(method="ft"), "settings changed"),
                (dict(training_time_seconds=-1), "invalid training time"),
            ]:
                path.write_text(json.dumps(dict(row, **change)))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                    compare.train_and_evaluate(*lora, resume=True)
