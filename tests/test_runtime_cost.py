"""Exercise the actual trainer's measurement boundaries without loading weights."""
import importlib
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from scripts import runtime_cost
from scripts.model.lora_trainer import LoRATrainer


report = importlib.import_module("analysis.lora.06_quality_cost")


class CostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "exp6_method_comparison/raw_runs/lora/size1000_seed42"
        self.cfg = dict(output_dir=str(self.job / "training"), seed=42, fp16=False,
                        warmup_ratio=.1, r=8, alpha=64, dropout=0)
        self.cuda = self.enter_patch(patch.object(torch.cuda, "is_available", return_value=False))
        self.model = torch.nn.Linear(4, 2)
        self.model.bias.requires_grad_(False)
        self.model.config = Mock()
        self.model.generation_config = Mock()
        self.runner = LoRATrainer.__new__(LoRATrainer)
        self.runner.tokenizer = Mock()
        self.runner.tgt_lang = "nob_Latn"
        self.runner.setup_model = Mock(return_value=self.model)
        self.runner.prepare_datasets = Mock(return_value=([], []))
        self.runner.training_args = Mock(return_value=Mock(fp16=False))
        self.trainer = self.enter_patch(patch("scripts.model.base_trainer.Seq2SeqTrainer")).return_value
        self.trainer.args.fp16 = False
        self.trainer.args.learning_rate = 1e-4
        self.trainer.state.global_step = 40
        self.trainer.evaluate.return_value = dict(eval_bleu=.58, eval_chrf=78, eval_chrf_pp=76, eval_loss=.7)

    def enter_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_both_studies_seed_before_model_setup(self):
        for study in ("lora", "peft"):
            config = dict(self.cfg, output_dir=str(self.root / study), seed=123)
            if study == "peft":
                config["use_cache"] = False
            with patch("scripts.model.base_trainer.set_seed") as seed:
                def setup(**kwargs):
                    seed.assert_called_once_with(123)
                    return self.model

                self.runner.setup_model.side_effect = setup
                self.runner.train([{}], [{"target": "reference"}], config)
                self.assertEqual(self.runner.validation_references, ["reference"])
                if study == "peft":
                    self.assertFalse(self.model.generation_config.use_cache)
                    self.assertFalse(self.model.config.use_cache)

    def test_legacy_peft_can_still_decode_validation_labels(self):
        config = dict(self.cfg, validation_reference="decoded")
        self.runner.train([{}], [{"target": "reference"}], config)
        self.assertIsNone(self.runner.validation_references)

    def test_training_evaluation_and_summary(self):
        with patch.object(runtime_cost, "time") as clock:
            clock.perf_counter.side_effect = [10, 15, 17, 18, 19.5]
            result = self.runner.train([{}] * 1000, [{"target": "reference"}], self.cfg)
            self.assertEqual(result["cost"], json.loads((self.job / "training/cost.json").read_text()))
            self.assertEqual(result["cost"]["learning_rate"], self.trainer.args.learning_rate)
            self.assertEqual(result["cost"]["val_chrf_pp"], 76)
            self.assertEqual(result["cost"]["backbone_dtype"], "torch.float32")
            self.assertEqual(result["cost"]["trainable_dtypes"], ["torch.float32"])
            with self.assertLogs("cost", level="INFO") as logs:
                runtime_cost.log_cost(logging.getLogger("cost"), result["cost"])
            self.assertIn("Training + validation: 5.00 s | including final save: 7.00 s", logs.output[0])
            self.assertIn("CPU | peak GPU memory: N/A", logs.output[0])
            self.assertIn("8/10 (80.00%)", logs.output[0])
            self.trainer.save_model.assert_called_once_with(result["final_model_path"])
            self.assertEqual(report.collect(self.root)[0]["status"], "missing_evaluation")
            runtime_cost.finish_cost(runtime_cost.start_cost(), self.job / "evaluation/cost.json",
                                     time_key="evaluation_wall_seconds", scope="test", seed=42,
                                     test_bleu=.6, test_chrf=79, test_chrf_pp=77)
        rows = report.collect(self.root)
        self.assertEqual(rows[0]["status"], "missing_result")
        self.assertEqual(report.summarize(rows)[0]["incomplete"], 1)
        self.assertEqual(list(report.comparison(rows)), [])

        (self.job / "metrics.json").write_text(json.dumps({"test_bleu": .6, "test_chrf": 79}))
        rows = report.collect(self.root)
        row = rows[0]
        self.assertEqual(row["trainable_parameters"], 8)
        self.assertEqual(row["total_parameters"], 10)
        self.assertEqual(row["training_wall_seconds"], 7)
        self.assertEqual(row["train_validation_seconds"], 5)
        self.assertEqual(row["evaluation_wall_seconds"], 1.5)
        self.assertIsNone(row["training_peak_mib"])
        self.assertEqual(list(report.comparison(rows))[0]["mean_test_chrf"], 79)
        self.assertEqual(list(report.comparison(rows))[0]["mean_test_chrf_pp"], 77)
        self.assertEqual(report.summarize(rows)[0]["completed"], 1)

    def test_cost_distinguishes_frozen_weights_from_trainable_parameters(self):
        backbone = torch.nn.Embedding(8, 4).half().requires_grad_(False)
        model = torch.nn.Sequential(backbone, torch.nn.Linear(4, 2))
        model.get_input_embeddings = lambda: backbone
        cost = runtime_cost.start_cost(model)
        self.assertEqual(cost["backbone_dtype"], "torch.float16")
        self.assertEqual(cost["trainable_dtypes"], ["torch.float32"])

    def test_cuda_peak_is_max_and_duration_is_sum(self):
        path = self.root / "exp1_data_scaling"
        with patch.object(torch, "cuda") as gpu, patch.object(runtime_cost, "time") as clock:
            gpu.is_available.return_value = True
            gpu.device_count.return_value = 1
            gpu.get_device_name.return_value = "mock device"
            gpu.max_memory_allocated.side_effect = [6 * 1024**2, 4 * 1024**2]
            clock.perf_counter.side_effect = [1, 5, 6, 8]
            for i in [1, 2]:
                runtime_cost.finish_cost(runtime_cost.start_cost(self.model),
                                         path / f"seed_{i}/training/cost.json",
                                         time_key="training_wall_seconds", scope="test")
                (path / f"seed_{i}/metrics.json").write_text("{}")
            self.assertEqual(gpu.synchronize.call_count, 4)
            self.assertEqual(gpu.reset_peak_memory_stats.call_count, 2)
        summary = report.summarize(report.collect(self.root))[0]
        self.assertEqual(summary["training_peak_mib"], 6)
        self.assertEqual(summary["measured_training_seconds"], 6)
        self.assertIsNone(summary["measured_evaluation_seconds"])

    def test_hidden_cuda_devices_are_not_queried(self):
        with patch.object(torch, "cuda") as gpu:
            gpu.is_available.return_value = True
            gpu.device_count.return_value = 0
            self.assertEqual(runtime_cost.start_cost()["device"], "cpu")
            gpu.get_device_name.assert_not_called()
            gpu.reset_peak_memory_stats.assert_not_called()

    def test_pruned_work_is_separate_and_counted_once(self):
        try:
            from optuna import TrialPruned
        except ModuleNotFoundError:
            self.skipTest("Requires optuna")
        folder = self.root / "exp3_optuna_stage1/trial_0/training"
        self.cfg.update(output_dir=str(folder), pruning_callback=Mock())
        self.trainer.train.side_effect = TrialPruned()
        with self.assertLogs("cost", level="INFO") as logs, self.assertRaises(TrialPruned):
            self.runner.train([{}], [{"target": "reference"}], self.cfg, logger=logging.getLogger("cost"))
        self.assertIn("Pruned at step 40", logs.output[0])
        self.assertFalse((folder / "cost.json").exists())
        self.assertEqual(json.loads((folder / "pruned_cost.json").read_text())["steps"], 40)
        summary = report.summarize(report.collect(self.root))[0]
        self.assertEqual((summary["completed"], summary["pruned"]), (0, 1))
        self.assertEqual(summary["measured_training_seconds"], summary["pruned_seconds_included"])

    def test_failed_export_has_no_completed_cost(self):
        self.trainer.save_model.side_effect = RuntimeError("export failed")
        with self.assertRaisesRegex(RuntimeError, "export failed"):
            self.runner.train([{}], [{"target": "reference"}], self.cfg)
        self.assertFalse(list(self.job.rglob("cost.json")))
        self.assertEqual(report.collect(self.root)[0]["status"], "missing_training")

    def test_invalid_values_do_not_leave_partial_json(self):
        path = self.root / "cost.json"
        with self.assertRaises(ValueError):
            runtime_cost.finish_cost(runtime_cost.start_cost(), path, time_key="training_wall_seconds",
                                     scope="test", val_bleu=float("nan"))
        self.assertEqual(list(self.root.iterdir()), [])
