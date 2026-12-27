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
from experiments.lora import c_optuna_stage2 as stage2
from experiments.lora import d_final_eval as final
from experiments.lora import e_lora_vs_ft as compare
from experiments.peft import a_train_peft as diagnostic
from experiments.peft import peft_config as registry
from scripts.data.data_loader import DataManager
from scripts.data.dataset import TranslationDataset, TranslationSample
from scripts.model.base_trainer import BaseTrainer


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
        self.trainer.train.return_value = dict(model=None, bleu=.61, chrf=78, loss=.7, cost=self.cost)
        self.trainer.generate_predictions.return_value = ["prediction"]

    def assert_cost_logs(self, training=1, evaluation=0):
        messages = [call.args[0] % call.args[1:] for call in self.log.info.call_args_list]
        self.assertEqual(sum("Training + validation: 5.00 s" in m for m in messages), training)
        self.assertEqual(sum("Test evaluation" in m for m in messages), evaluation)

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
        candidate = dict(r=8, alpha=64, dropout=.2)
        grid_cfg = grid.build_train_config(self.cfg, **candidate, config_output_dir=self.out)
        stage_cfg = stage2.build_train_config(self.cfg, candidate, 123, self.out)
        final_cfg = final.build_train_config(self.cfg, **candidate, seed=456, seed_dir=self.out)
        ft = compare.build_train_config(self.cfg, "ft", 42, self.out)
        lora = compare.build_train_config(self.cfg, "lora", 42, self.out)

        self.assertEqual(grid_cfg["seed"], self.cfg["project"]["seed"])
        self.assertEqual(stage_cfg["seed"], 123)
        self.assertEqual(final_cfg["seed"], 456)
        self.assertEqual(final_cfg["save_total_limit"], 2)
        self.assertEqual(lora["save_total_limit"], 1)
        self.assertEqual(lora["r"], self.cfg["lora"]["r"])
        self.assertNotIn("r", ft)
        self.assertFalse(ft["fp16"])
        self.assertEqual(ft["learning_rate"], self.cfg["training"]["ft_lr"])
        self.assertEqual(lora["learning_rate"], self.cfg["training"]["lr"])
        for settings in (grid_cfg, stage_cfg, final_cfg, ft, lora):
            self.assertEqual(settings["generation_num_beams"], self.cfg["generation"]["num_beams"])
            self.assertEqual(settings["warmup_ratio"], self.cfg["training"]["warmup_ratio"])

    def test_optuna_schedule_without_running_a_study(self):
        from experiments.lora import c_optuna_stage1 as stage1

        settings = stage1.build_train_config(self.cfg, 8, 64, 0, self.out)
        options = BaseTrainer.training_args(None, settings)
        self.assertEqual((options.eval_strategy, options.eval_steps), ("steps", 40))
        self.assertEqual(options.save_strategy, "no")
        self.assertFalse(options.load_best_model_at_end)
        self.assertFalse(settings["save_final_model"])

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
        evaluator.evaluate_all.side_effect = lambda *args: dict(bleu=.55, chrf=72)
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
                self.assertEqual(record["parameter_counts"]["trainable_percent"], 25)
                for split in ("npd", "equinor"):
                    self.assertTrue((path / split / "cost.json").is_file())
                    self.assertTrue((path / f"{split}_predictions.json").is_file())
            train, val = trainer.train.call_args.args[:2]
            self.assertEqual([row["source"] for row in train], ["train", "train"])
            self.assertEqual([row["source"] for row in val], ["val"])
            baseline = dict(method="zero_shot", seed=42, parameters={})
            with patch.object(diagnostic, "zero_shot", return_value=(None, {"train_size": 0})):
                diagnostic.run_job(cfg, baseline, registry.BASELINES)
                path = self.out / registry.BASELINES / "zero_shot/seed_42/result.json"
                info = json.loads(path.read_text())["metadata"]
                self.assertEqual(set(info["data"]), {"test", "equinor", "glossary"})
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
        for key in registry.DOMAIN_METRICS:
            grid["npd_" + key] = .5 if key == "number_preservation" else 1.0
        best = grid.groupby("method").config_id.first().to_dict()
        args = grid, best, self.out, "npd", [("oil", "olje")], "v2", 16, 42

        # Step 2: Every paired difference must stay zero in every replicate.
        with patch.object(bootstrap, "read_json", return_value=rows) as read:
            pairs, effects = bootstrap.paired_results(*args)
            self.assertEqual(read.call_count, len(grid))
        self.assertAlmostEqual(pairs[0]["observed_a"], chrf)
        for pair in pairs:
            self.assertEqual((pair["ci_low"], pair["ci_high"]), (0, 0))
        for row in effects:
            for key in ("interaction", "dominance_gap", "capacity_effect", "magnitude_effect"):
                self.assertEqual((row[key], row[key + "_ci_low"], row[key + "_ci_high"]), (0, 0, 0))
        with patch.object(bootstrap, "read_json", side_effect=[rows, rows[::-1]]):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                bootstrap.paired_results(*args)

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

    def test_legacy_peft_uses_decoded_labels_and_m2m_language_ids(self):
        runner = Mock(validation_references=None, tgt_lang="no", source_prefix="")
        runner.tokenizer.get_lang_id.return_value = 57
        self.assertEqual(BaseTrainer.forced_bos_token_id(runner), 57)
        runner.tokenizer.pad_token_id = 1
        runner.tokenizer.batch_decode.side_effect = [["translation"], ["reference"]]
        runner.evaluator.compute_bleu.return_value = {"bleu": .5}
        runner.evaluator.compute_chrf.return_value = {"chrf": 70}
        scores = BaseTrainer.compute_metrics(runner, (np.array([[2, 1]]), np.array([[3, -100]])))
        self.assertEqual(scores, {"bleu": .5, "chrf": 70})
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
        with patch.object(grid, "run_one_config") as run:
            with self.assertRaises(FileExistsError):
                grid.train_jobs(self.cfg, [(8, 64, 0.0), (16, 64, 0.0)], self.out, self.log)
            run.assert_not_called()

    def test_legacy_time_is_not_used_as_pre_export_time(self):
        row = dict(method="ft", data_size=100, test_bleu=.6, test_chrf=78, training_time_seconds=9)
        compare.save_report([row, dict(row, train_validation_seconds=5)], self.out, self.log)
        summary = pd.read_csv(self.out / "summary.csv")
        self.assertEqual(summary.loc[0, "time_mean"], 9)
        self.assertTrue(pd.isna(summary.loc[0, "train_validation_seconds_mean"]))

    def test_validation_uses_original_references(self):
        runner = Mock()
        runner.validation_references = ["full reference including the end"]
        runner.tokenizer.pad_token_id = 1
        runner.tokenizer.batch_decode.return_value = ["prediction"]
        runner.evaluator.evaluate_all.return_value = dict(bleu=.61, chrf=78)
        BaseTrainer.compute_metrics(runner, (np.array([[12, -100]]), np.array([[3]])))
        runner.evaluator.evaluate_all.assert_called_once_with([], ["prediction"], runner.validation_references)
        runner.tokenizer.batch_decode.assert_called_once()
        np.testing.assert_array_equal(runner.tokenizer.batch_decode.call_args.args[0], [[12, 1]])

    def test_scaling_does_not_read_test(self):
        del self.cfg["data"]["test"]
        train, val = DataManager(self.cfg).load_train_val()
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            args = (100, 42, self.cfg, train, val, self.out, self.log)
            row = scaling.run_one(*args)
            self.assert_cost_logs()
            self.assertNotIn("test_bleu", row)
            self.trainer.generate_predictions.assert_not_called()
            with self.assertRaises(FileExistsError):
                scaling.run_one(*args)
        cfg = self.trainer.train.call_args.args[-1]
        cfg["fp16"] = False
        options = BaseTrainer.training_args(None, cfg)
        self.assertEqual(options.eval_strategy, "epoch")
        self.assertEqual(options.save_strategy, "epoch")
        self.assertEqual(options.get_warmup_steps(21), 3)

    def test_grid_logs_cost_without_changing_metrics(self):
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            row = grid.run_one_config(8, 64, 0.0, self.cfg, [], [], self.out, self.log)
        self.assert_cost_logs()
        self.assertNotIn("cost", row)
        self.assertIn("training_time_seconds", row)

    def test_grid_failures_propagate(self):
        self.trainer.train.side_effect = RuntimeError("interrupted")
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                grid.train_jobs(self.cfg, [(8, 64, 0.0), (16, 64, 0.0)], self.out, self.log)
        self.trainer.train.assert_called_once()
        self.assertFalse(list(self.out.rglob("metrics.json")))

    def test_stage2_stops_on_failure_and_preserves_previous_seed(self):
        self.cfg["experiment"]["seeds"] = [42, 123, 456]
        candidate = dict(r=8, alpha=64, dropout=0, bleu=.6)
        args = ([candidate], self.cfg, [], [], self.out, self.log)
        success = self.trainer.train.return_value
        self.trainer.train.side_effect = [success, RuntimeError("interrupted")]
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                stage2.run_all(*args)
            first = self.out / "config_0_run_0" / "metrics.json"
            original = first.read_bytes()
            self.assertEqual(json.loads(original)["seed"], 42)
            self.assertFalse((self.out / "config_0_run_2").exists())
            with self.assertRaises(FileExistsError):
                stage2.run_all(*args)
            self.assertEqual(first.read_bytes(), original)
        self.assertEqual(self.trainer.train.call_count, 2)
        self.assert_cost_logs()

    def test_stage2_resume_reuses_only_verified_seeds(self):
        self.cfg["experiment"]["seeds"] = [42, 123]
        candidate = dict(r=8, alpha=64, dropout=0, bleu=.6, chrf=76)
        args = ([candidate], self.cfg, [], [], self.out, self.log)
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
            rows = stage2.run_all(*args, resume=True)
            self.trainer.train.assert_called_once()
            self.assertEqual(self.trainer.train.call_args.args[2]["seed"], 123)
            self.assertEqual([r["val_bleu"] for r in rows], [.62, .61])
            self.assertEqual(json.loads((first / "metrics.json").read_text()), record)
            self.assertFalse((interrupted / "metrics.json").exists())
            self.assertTrue((self.out / "config_0_run_1_retry_1/metrics.json").is_file())
            with self.assertRaises(ValueError):
                stage2.resume_seed(first, dict(candidate, r=16), 0, 42)
            with self.assertRaises(ValueError):
                stage2.resume_seed(first, candidate, 0, 456)
            (training / "cost.json").write_text(json.dumps(dict(cost, val_bleu=.5)))
            with self.assertRaisesRegex(ValueError, "disagree"):
                stage2.resume_seed(first, candidate, 0, 42)

    def test_pruning_and_trial_export(self):
        try:
            import optuna
        except ModuleNotFoundError:
            self.skipTest("Requires optuna from Environment.yml")
        from experiments.lora import c_optuna_stage1 as stage1

        def simulate(train, val, cfg, *, logger):
            self.assertIs(logger, self.log)
            cfg["fp16"] = False
            args = BaseTrainer.training_args(None, cfg)
            self.assertEqual(args.eval_strategy, "steps")
            callback = cfg["pruning_callback"]
            score = .8 if callback.trial.number == 0 else .2
            state = SimpleNamespace(global_step=args.eval_steps, max_steps=125)
            callback.on_evaluate(args, state, None, metrics={"eval_bleu": score})
            return dict(bleu=score, chrf=75, loss=.8, cost=self.cost)

        self.cfg["experiment"]["num_trials"] = 2
        self.trainer.train.side_effect = simulate
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            study = stage1.run_study(self.cfg, [], [], self.out, self.log)
        self.assertEqual(study.trials[1].state, optuna.trial.TrialState.PRUNED)
        self.assert_cost_logs()
        stage1.save_report(study, self.out, self.log, 5)
        self.assertIn("chrf", (self.out / "results.csv").read_text().splitlines()[0].split(","))
        candidates = json.loads((self.out / "top_configs.json").read_text())
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["trials"], [0])

    def test_optuna_stops_on_failure_without_publishing_candidates(self):
        try:
            import optuna  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("Requires optuna from Environment.yml")
        from experiments.lora import c_optuna_stage1 as stage1

        self.cfg["experiment"]["num_trials"] = 2
        self.trainer.train.side_effect = [self.trainer.train.return_value, RuntimeError("interrupted")]
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                stage1.run_study(self.cfg, [], [], self.out, self.log)
        self.assertTrue((self.out / "trial_0/result.json").is_file())
        self.assertFalse((self.out / "top_configs.json").exists())

    def test_incomplete_stage2_keeps_report_but_no_winner(self):
        rows = [dict(config_id=0, seed=42, val_bleu=.61, val_chrf=78, val_loss=.7),
                dict(config_id=0, seed=123, failed=True)]
        with self.assertRaises(ValueError):
            stage2.save_report(rows, self.out, self.log, [42, 123], 1)
        self.assertTrue((self.out / "summary.csv").exists())
        self.assertFalse((self.out / "best_config.json").exists())

    def test_stage2_winner_and_final_override(self):
        folder = self.out / "exp4_optuna_stage2"
        folder.mkdir()
        with patch.object(final, "run_root", return_value=self.out):
            with self.assertRaises(FileNotFoundError):
                final.load_best_config(self.cfg, None, None, None, self.log)
            rows = [dict(config_id=i, r=r, alpha=64, dropout=0, seed=s, val_bleu=b,
                         val_chrf=78, val_loss=.7, training_time=1, model_path="")
                    for i, (r, b) in enumerate([(8, .61001), (16, .61002)]) for s in (42, 123)]
            stage2.save_report(rows, folder, self.log, [42, 123], 2)
            self.assertEqual(final.load_best_config(self.cfg, None, None, None, self.log), (16, 64, 0))
            self.assertEqual(final.load_best_config(self.cfg, 32, 32, .1, self.log), (32, 32, .1))
            with self.assertRaises(ValueError):
                final.load_best_config(self.cfg, 8, None, None, self.log)

    def test_missing_comet_does_not_discard_predictions(self):
        evaluator = Mock()
        evaluator.evaluate_all.return_value = dict(bleu=.62, chrf=79, comet=None)
        with patch("scripts.model.lora_trainer.LoRATrainer.from_config", return_value=self.trainer):
            test = TranslationDataset([TranslationSample("s", "r")])
            data = ([], [], test, final.get_texts(test))
            row = final.run_one_seed(42, (8, 64, 0), self.cfg, data, evaluator, self.out, self.log)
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
        evaluator = Mock()
        evaluator.evaluate_all.return_value = dict(bleu=.6, chrf=77)
        ds = TranslationDataset([TranslationSample("s", "t")])
        with patch.object(compare, "get_trainer", return_value=self.trainer):
            rows = compare.run_all(["lora", "ft"], [1], [42], self.cfg, ds, ds, ds,
                                   evaluator, self.out, self.log)
        self.assertEqual(rows[0]["lora"], self.cfg["lora"])
        self.assert_cost_logs(training=2, evaluation=2)
        self.assertIsNone(rows[1]["lora"])
        saved = compare.load_paired_results(self.out, [42])
        self.assertEqual(len(saved), 2)
        compare.save_report(saved, self.out, self.log)
        summary = pd.read_csv(self.out / "summary.csv")
        self.assertEqual(summary["train_validation_seconds_mean"].tolist(), [5, 5])
        self.assertIn("time_mean", summary)
        self.assertEqual(len(list(self.out.glob("*/size*/evaluation/cost.json"))), 2)
