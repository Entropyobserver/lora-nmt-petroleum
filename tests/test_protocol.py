"""Lightweight checks also run in the release without ML dependencies."""
import json
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import yaml

from experiments.lora import a_data_scaling as scaling, b_gridsearch as grid
from experiments.lora import c_optuna_stage1 as stage1
from experiments.lora import e_lora_vs_ft as compare
from experiments.peft import a_train_peft as training, e_summary as reports
from experiments.peft import f_bootstrap as bootstrap
from experiments.peft import peft_config as registry
from experiments.peft import b_train_baselines as baselines, d_eval_comet as comet
from scripts.data.data_loader import check_inputs, training_size
from scripts.evaluation.base_evaluator import BaseEvaluator, check_scores
from scripts.evaluation.terminology_metrics import (
    build_target_index, domain_scores, number_preservation, terminology_metrics,
)
from scripts.experiment import experiment_dir, metrics_files, prepare_report, require_complete, run_root


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        # Never write test fixtures into the user's experiment storage.
        env = patch.dict(os.environ, MT_OIL_OUTPUT_ROOT="")
        env.start()
        self.addCleanup(env.stop)

    def test_numeric_formats_repetition_and_identifiers(self):
        def score(source, prediction, scoring="v2"):
            return number_preservation([source], [prediction], scoring=scoring)["number_preservation"]

        self.assertEqual(score("3.5", "3,5", "legacy"), 0)
        self.assertEqual(score("3.5", "3,5"), 1)
        self.assertEqual(score("1,234.50", "1\u00a0234,50"), 1)
        self.assertEqual(score("2002 and 2002", "2002", "legacy"), 1)
        self.assertEqual(score("2002 and 2002", "2002"), .5)
        self.assertEqual(score("-3.5", "3,5"), 0)
        self.assertEqual(score("31/2-1", "31/2-2"), 0)
        self.assertEqual(score("2002-2005", "2002 to 2005"), 1)
        self.assertEqual(number_preservation(["1", "2"], ["2", "1"])["numbers_preserved"], 0)
        with self.assertRaises(ValueError):
            number_preservation(["1", "2"], ["1"])

    def test_term_boundaries_forms_and_bootstrap_parity(self):
        pairs = [("pio", "pad"), ("exploration well", "letebr\u00f8nn")]
        sources = ["Pioneer", "PIO.", "Exploration wells"]
        predictions = ["padding", "(PAD)", "letebr\u00f8nnene"]
        self.assertEqual(terminology_metrics(sources, predictions, pairs, scoring="legacy")["term_hits"], 3)
        scores = terminology_metrics(sources, predictions, pairs)
        self.assertEqual(scores["term_hits"], 2)
        self.assertEqual(scores["term_prediction_instances"], 2)
        self.assertEqual(terminology_metrics(["PIO"], ["padding"], pairs)["term_hits"], 0)
        rows = [dict(source=s, prediction=t, reference=t) for s, t in zip(sources, predictions)]
        rows.append(dict(source="3.5 and 3.5", prediction="3,5", reference="3,5"))
        for scoring in ("legacy", "v2"):
            prepared = bootstrap.prepare_prediction_rows(rows, pairs, build_target_index(pairs), scoring)
            pooled = bootstrap.aggregate_rows(prepared)
            direct = domain_scores(sources + ["3.5 and 3.5"], predictions + ["3,5"], pairs, scoring=scoring)
            for key in ("term_precision", "term_recall", "term_f1", "number_preservation"):
                self.assertEqual(pooled[key], direct[key])

    def test_rescoring_does_not_change_archive(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with self.assertRaises(FileNotFoundError):
                bootstrap.load_prepared_predictions(root, "ia3", "missing", 42, "npd", [], {}, "v2")
            folder = root / "zero_shot/seed_42"
            folder.mkdir(parents=True)
            original = dict(baseline="zero_shot", seed=42, tests={"npd": {"bleu": .5, "number_preservation": 0}})
            path = folder / "result.json"
            path.write_text(json.dumps(original))
            glossary = root / "terms.json"
            glossary.write_text("[]")
            with self.assertRaises(FileNotFoundError):
                reports.collect_results(root, baseline=True, scoring="v2", glossary=glossary)
            (folder / "npd_predictions.json").write_text(json.dumps([dict(source="3.5", prediction="3,5")]))
            table = reports.collect_results(root, baseline=True, scoring="v2", glossary=glossary)
            self.assertEqual(table.iloc[0]["npd_number_preservation"], 1)
            self.assertEqual(table.iloc[0]["npd_bleu"], .5)
            self.assertEqual(json.loads(path.read_text()), original)

    def test_comet_failure_is_not_a_zero_score(self):
        evaluator = BaseEvaluator.__new__(BaseEvaluator)
        evaluator.use_comet = True
        evaluator.comet_model = None
        args = (["source"], ["prediction"], ["reference"])
        self.assertEqual(evaluator.compute_comet(*args)["comet_status"], "load_failed")
        evaluator.comet_model = Mock()
        evaluator.comet_model.predict.return_value = dict(system_score=float("nan"), scores=[.5])
        self.assertEqual(evaluator.compute_comet(*args)["comet_status"], "non_finite")
        evaluator.comet_model.predict.side_effect = RuntimeError("offline")
        result = evaluator.compute_comet(*args)
        self.assertIsNone(result["comet"])
        self.assertEqual(result["comet_status"], "prediction_failed")

    def test_peft_jobs_and_archive_isolation(self):
        cfg = registry.read_config()
        seeds = cfg["experiment"]["seeds"]
        jobs = registry.diagnostic_jobs(seeds)
        self.assertEqual(len(jobs), 60)
        self.assertEqual([j["seed"] for j in jobs[:3]], [42, 123, 456])
        self.assertEqual([j["method"] for j in jobs[::12]], ["lora", "prefix", "ia3", "bitfit", "adapter"])
        self.assertEqual(jobs[3]["config_id"], "r8_alpha64")
        self.assertEqual(jobs[24]["parameters"]["feedforward_modules"], [])
        self.assertEqual(registry.robustness_config(cfg, registry.M2M)["model"]["tgt_lang"], "no")
        source, review = registry.study_paths(cfg, archive=True)
        self.assertEqual(source, registry.ROOT / "outputs/peft")
        self.assertEqual(review, run_root(cfg) / "archive_review")
        self.assertEqual(registry.report_paths(cfg, True), (source, review, "legacy"))
        self.assertEqual(registry.report_paths(cfg, True, "v2"), (source, review / "v2", "v2"))
        cfg["paths"]["output_dir"] = "outputs/lora/runs/crossed"
        with self.assertRaises(ValueError):
            run_root(cfg)

    def test_peft_method_settings_and_array_order(self):
        cfg = registry.read_config()
        grids = cfg["methods"]
        methods = registry.ALL_METHODS
        jobs = registry.diagnostic_jobs([42, 123, 456], methods, grids=grids)
        self.assertEqual(len(jobs), 60)
        original = registry.diagnostic_jobs([42, 123, 456], methods[:4], grids=grids)
        self.assertEqual(jobs[:48], original)
        self.assertEqual(jobs[36]["parameters"]["bias_scope"], "attention")
        self.assertEqual(jobs[42]["parameters"]["bias_scope"], "all")
        self.assertEqual(jobs[48]["parameters"]["adapter_type"], "nllb_post_ffn_v1")
        self.assertEqual([job["config_id"] for job in jobs[::3]], [
            "r8_alpha16", "r8_alpha64", "r32_alpha16", "r32_alpha64",
            "tokens10_lr1e-4", "tokens10_lr5e-4", "tokens50_lr1e-4", "tokens50_lr5e-4",
            "attn_lr1e-4", "attn_lr5e-4", "attn_ffn_lr1e-4", "attn_ffn_lr5e-4",
            "bias_attention_lr1e-4", "bias_attention_lr5e-4", "bias_all_lr1e-4", "bias_all_lr5e-4",
            "rf32_lr5e-5", "rf32_lr1e-4", "rf8_lr5e-5", "rf8_lr1e-4",
        ])
        grids["prefix"]["num_virtual_tokens"] = [12, 50]
        changed = registry.diagnostic_jobs([42, 123, 456], methods, grids=grids)
        self.assertEqual(changed[12]["parameters"]["num_virtual_tokens"], 12)
        self.assertEqual(changed[:12] + changed[24:], jobs[:12] + jobs[24:])
        grids["prefix"]["lr"] = [1e-4, 1e-4]
        with self.assertRaisesRegex(ValueError, "distinct"):
            registry.diagnostic_jobs([42], methods, grids=grids)

    def test_equinor_is_not_an_npd_split(self):
        cfg = registry.read_config()
        self.assertEqual(set(cfg["data"]), {"train", "val", "test"})
        self.assertIn("equinor", cfg["evaluation"])
        shared = registry.read_shared_config()
        shared["peft"]["equinor_test"] = shared["data"]["val"]
        with patch.object(registry, "read_shared_config", return_value=shared):
            with self.assertRaisesRegex(ValueError, "external test"):
                registry.read_config()

    def test_peft_inputs_must_stay_in_project_data(self):
        for section, key in (("data", "train"), ("peft", "equinor_test"), ("peft", "glossary")):
            shared = registry.read_shared_config()
            shared[section][key] = "data/../../another_project/data/file.json"
            with self.subTest(key=key), patch.object(registry, "read_shared_config", return_value=shared):
                with self.assertRaisesRegex(ValueError, "project's data/"):
                    registry.read_config()

    def test_archived_peft_baseline_and_incomplete_grid(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "zero_shot/seed_42/result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(baseline="zero_shot", seed=42, tests={})))
            table = reports.collect_results(Path(work), baseline=True)
            self.assertEqual(table.iloc[0]["method"], "zero_shot")
        seeds = [42, 123, 456]
        grid = pd.DataFrame(registry.diagnostic_jobs(seeds, ["lora"]))
        grid["validation_bleu"] = .5
        grid["npd_comet_status"] = "load_failed"
        grid["npd_comet"] = None
        self.assertTrue(reports.summarize_by_config(grid)["npd_comet_mean"].isna().all())
        reports.check_grid(grid, seeds)
        with self.assertRaises(ValueError):
            reports.check_grid(grid.iloc[:-1], seeds)

    def test_bootstrap_reads_each_prediction_file_once(self):
        grid = pd.DataFrame(registry.diagnostic_jobs([42, 123], ["lora", "ia3"]))
        best = grid.groupby("method")["config_id"].first().to_dict()
        rows = [dict(source="oil 3.5", prediction="olje 3,5", reference="olje 3,5")]
        with patch.object(bootstrap, "read_json", return_value=rows) as read:
            pairs, effects = bootstrap.bootstrap_results(
                grid, best, Path("grid"), "npd", [("oil", "olje")], "v2", 2, np.random.default_rng(42)
            )
        paths = [call.args[0] for call in read.call_args_list]
        self.assertEqual(len(paths), len(grid))
        self.assertEqual(len(set(paths)), len(grid))
        self.assertEqual(len(pairs), len(bootstrap.BOOTSTRAP_METRICS))
        self.assertIn("sentence_chrf_pp", [row["metric"] for row in pairs])
        self.assertTrue(all(row["observed_delta"] == 0 for row in pairs))
        self.assertEqual(len(effects), 2 * len(bootstrap.BOOTSTRAP_METRICS))

    def test_bootstrap_uses_unrounded_validation_winner(self):
        seeds = [42, 123, 456]
        grid = pd.DataFrame(registry.diagnostic_jobs(seeds, ["lora"]))
        grid["validation_bleu"] = [.8, .5, .5, .60000004, .60000004, .60000004] + [.4] * 6
        grid["npd_bleu"] = [.9] * 3 + [.3] * 9
        grid["validation_chrf_pp"] = [90] * 3 + [55] * 9
        grid["npd_chrf_pp"] = [74, 76, 78] * 4
        grid["equinor_chrf_pp"] = [66, 68, 70] * 4
        summary = reports.summarize_by_config(grid)
        best = reports.best_configs(summary)
        self.assertEqual(best.iloc[0]["config_id"], "r8_alpha64")
        self.assertEqual(best.iloc[0]["validation_chrf_pp_mean"], 55)
        self.assertEqual(best.iloc[0]["npd_chrf_pp_mean"], 76)
        self.assertEqual(best.iloc[0]["equinor_chrf_pp_std"], 2)
        reports.add_gains(best, {"npd_chrf_pp": 66})
        self.assertEqual(best.iloc[0]["npd_chrf_pp_gain"], 10)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            grid.to_csv(folder / "results.csv", index=False)
            best.round(6).to_csv(folder / "best_configs.csv", index=False)
            _, winners = bootstrap.load_results(folder, seeds)
            self.assertEqual(winners, {"lora": "r8_alpha64"})
            with self.assertRaisesRegex(ValueError, "Expected v2"):
                bootstrap.load_results(folder, seeds, "v2")
            best["config_id"] = "r8_alpha16"
            best.to_csv(folder / "best_configs.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Validation winners"):
                bootstrap.load_results(folder, seeds)
        grid.loc[0, "validation_bleu"] = float("nan")
        with self.assertRaises(ValueError):
            reports.check_grid(grid, seeds)

    def test_legacy_m2m_recovers_winner_without_writing_a_table(self):
        seeds = [42, 123, 456]
        grid = pd.DataFrame(registry.diagnostic_jobs(seeds, ["lora"]))
        grid["validation_bleu"] = [.6] * 3 + [.60000004] * 3 + [.5] * 6
        grid["validation_chrf"], grid["train_size"] = 70, 8000
        for test in ("npd", "equinor"):
            for metric in registry.PRIMARY_METRICS:
                grid[f"{test}_{metric}"] = .5
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / registry.M2M
            folder.mkdir()
            grid.to_csv(folder / "results.csv", index=False)
            _, best = bootstrap.load_results(folder, seeds)
            self.assertEqual(best, {"lora": "r8_alpha64"})
            self.assertFalse((folder / "best_configs.csv").exists())
            with self.assertRaises(FileNotFoundError):
                bootstrap.load_results(folder, seeds, paired=True)
            grid.iloc[:1].to_csv(folder / "best_configs.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Validation winners"):
                bootstrap.load_results(folder, seeds)

    def test_peft_plans_do_not_replace_each_other(self):
        with tempfile.TemporaryDirectory() as work, patch.object(training, "experiment_dir", return_value=Path(work)):
            for method in (None, *registry.ALL_METHODS):
                args = ["train", "--write-jobs"]
                if method:
                    args += ["--method", method]
                with patch("sys.argv", args):
                    training.main()
            jobs = json.loads((Path(work) / "diagnostic_jobs.json").read_text())
            self.assertEqual(len(jobs), 60)
            for method in registry.ALL_METHODS:
                plan = Path(work) / f"diagnostic_jobs_{method}.json"
                self.assertEqual(json.loads(plan.read_text()), [j for j in jobs if j["method"] == method])
                with self.assertRaises(FileExistsError):
                    training.write_json(plan, [])
            with self.assertRaises(ValueError):
                training.write_json(Path(work) / "invalid.json", float("nan"))
            self.assertFalse((Path(work) / "invalid.json").exists())

    def test_skip_only_complete_peft_jobs(self):
        job = registry.diagnostic_jobs([42])[0]
        cfg = registry.read_config()
        scores = dict(bleu=.55, chrf=72, **dict.fromkeys(registry.DOMAIN_METRICS, .5))
        with tempfile.TemporaryDirectory() as work, patch.object(training, "get_trainer") as trainer, \
                patch.object(training, "make_train_config", return_value=job["parameters"]):
            root = Path(work)
            cfg["paths"]["data_dir"] = str(root)
            for filename in (*cfg["data"].values(), *cfg["evaluation"].values()):
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original")
            metadata = dict(model=cfg["model"], scoring=cfg["scoring"], settings=job["parameters"],
                            data=training.input_records(cfg, job))
            record = dict(job, metadata=metadata, train_size=8000, validation=dict(scores, loss=.7),
                          tests=dict(npd=scores, equinor=scores))
            (root / "training").mkdir()
            training.write_json(root / "training/cost.json",
                                dict(seed=42, status="completed", train_samples=8000, **job["parameters"]))
            for test in record["tests"]:
                (root / test).mkdir()
                training.write_json(root / test / "cost.json", dict(seed=42, status="completed", sample_count=1))
                training.write_json(root / f"{test}_predictions.json", [dict(source="a", reference="b", prediction="c")])
            result = root / "result.json"
            training.write_json(result, record)
            with patch.object(training, "job_directory", return_value=root):
                training.run_job(cfg, job, registry.GRID)
                with self.assertRaises(ValueError):
                    training.run_job(cfg, dict(job, seed=123), registry.GRID)
                with self.assertRaisesRegex(ValueError, "Parameters changed"):
                    training.run_job(cfg, dict(job, parameters=dict(job["parameters"], r=32)), registry.GRID)
                with self.assertRaisesRegex(ValueError, "COMET"):
                    training.run_job(cfg, job, registry.GRID, comet=True)
                glossary = root / cfg["evaluation"]["glossary"]
                glossary.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Input files changed"):
                    training.run_job(cfg, job, registry.GRID)
                glossary.write_text("original")
                (root / "npd_predictions.json").write_text("[]")
                with self.assertRaisesRegex(ValueError, "Incomplete npd"):
                    training.run_job(cfg, job, registry.GRID)
                result.write_text("{")
                with self.assertRaises(json.JSONDecodeError):
                    training.run_job(cfg, job, registry.GRID)
                (root / "failed.json").write_text("{}")
                with self.assertRaisesRegex(FileExistsError, "Unfinished"):
                    training.run_job(cfg, job, registry.GRID)
                trainer.assert_not_called()
                self.assertEqual(result.read_text(), "{")

    def test_comet_preview_does_not_block_formal_scores(self):
        cfg = registry.read_config()
        args = SimpleNamespace(backbone="opus", seed=42, all_seeds=False, preview=False)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source, output = root / "jobs", root / "reports"
            jobs = registry.diagnostic_jobs([42], ["lora"])
            paths = [source / registry.OPUS / "lora" / job["config_id"] for job in jobs]
            paths.append(source / registry.OPUS / "zero_shot")
            for folder in paths:
                run = folder / "seed_42"
                run.mkdir(parents=True)
                for file in ("result.json", "npd_predictions.json", "equinor_predictions.json"):
                    (run / file).write_text("{}")
                if folder == paths[0]:
                    with self.assertRaisesRegex(ValueError, "Unfinished"):
                        list(comet.plan_scores(cfg, args, source, output))
                    args.preview = True
                    (preview, name, seed, tasks), = comet.plan_scores(cfg, args, source, output)
                    self.assertEqual(len(tasks), 2)
                    self.assertEqual(preview, output / "preview/jobs_1")
                    comet.save_scores(preview, name, seed, [dict(comet=.8, sentence_scores=[.8])])
                    self.assertFalse(comet.saved_scores(output, registry.OPUS, [42]))
            args.preview = False
            (target, _, _, tasks), = comet.plan_scores(cfg, args, source, output)
            self.assertEqual(target, output)
            self.assertEqual(len(tasks), 10)

    def test_summary_checks_the_whole_batch_before_writing_a_new_version(self):
        cfg = registry.read_config()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            old = root / "v2/paired" / registry.OPUS / "results.csv"
            old.parent.mkdir(parents=True)
            old.write_text("original")

            def tables(name, cfg, args, source, reports, scoring, hashes):
                return {reports / registry.BACKBONES[name].folder / "results.csv": pd.DataFrame({"seed": [42]})}

            with patch.object(registry, "study_paths", return_value=(root, root)), \
                    patch.object(reports, "input_hashes", return_value={}), \
                    patch.object(reports, "summarize_backbone", side_effect=tables), \
                    patch("sys.argv", ["summary", "--backbone", "all"]):
                with self.assertRaises(FileExistsError):
                    reports.main()
                self.assertEqual(list(root.rglob("*.csv")), [old])
                with patch("sys.argv", ["summary", "--backbone", "all", "--report-version", "2"]):
                    reports.main()
                    with self.assertRaises(FileExistsError):
                        reports.main()
                _, version, _ = registry.report_paths(cfg, False, "v2", "paired", 2)
                self.assertEqual(len(list(version.glob("*/results.csv"))), 3)
                self.assertEqual(old.read_text(), "original")

    def test_comet_checks_all_seeds_before_loading_the_model(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            report = root / registry.GRID / "representative_comet_456.csv"
            report.parent.mkdir()
            report.write_text("original")
            with patch.object(comet, "study_paths", return_value=(root, root)), \
                    patch.object(comet, "BaseEvaluator") as evaluator, \
                    patch("sys.argv", ["comet", "--all-seeds"]):
                with self.assertRaises(FileExistsError):
                    comet.main()
                evaluator.assert_not_called()
            self.assertEqual(report.read_text(), "original")
            self.assertEqual(list(report.parent.iterdir()), [report])

    def test_bootstrap_protects_the_whole_batch_and_separates_settings(self):
        args = SimpleNamespace(backbone="nllb", statistics="paired", test="both", unit="sentence", comet=False,
                               n_bootstrap=1000, seed=2026)
        results = {"npd": ({"nllb": ([{"value": 1}], [{"value": 2}])}, [])}
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = Path(registry.GRID) / "bootstrap_dominance_gaps_npd.csv"
            (root / path).parent.mkdir()
            (root / path).write_text("original")
            with self.assertRaises(FileExistsError):
                bootstrap.save_results(results, root, "v2", args)
            self.assertEqual(list((root / path).parent.iterdir()), [root / path])
            self.assertEqual((root / path).read_text(), "original")

            args.backbone = "all"
            models = dict(results["npd"][0], m2m100=([], [{"value": 3}]), opus=([], [{"value": 4}]))
            bootstrap.save_results({"npd": (models, [{"delta": 1}])}, root, "v2", args)
            self.assertTrue((root / "joint" / path).is_file())
            self.assertTrue((root / "joint/cross_backbone_npd_sentence.csv").is_file())
            self.assertEqual((root / path).read_text(), "original")

            args.backbone = "nllb"
            for count, seed in ((5000, 2026), (1000, 42)):
                args.n_bootstrap, args.seed = count, seed
                bootstrap.save_results(results, root, "v2", args)
                self.assertTrue((root / f"bootstrap_{count}_seed_{seed}" / path).is_file())
                with self.assertRaises(FileExistsError):
                    bootstrap.save_results(results, root, "v2", args)

    def test_paired_statistics_and_scoring_are_independent(self):
        cfg = registry.read_config()
        source, legacy, _ = registry.report_paths(cfg, True)
        paired = registry.report_paths(cfg, True, "legacy", "paired")
        self.assertEqual(paired, (source, legacy / "paired", "legacy"))
        self.assertEqual(registry.report_paths(cfg, True, "v2", "paired")[1], legacy / "v2/paired")
        effects = reports.factorial_effects(5, 6, 1, 4)
        self.assertEqual(effects["capacity_effect"], -3)
        self.assertEqual(effects["magnitude_effect"], 2)
        self.assertEqual(effects["signed_gap"], 5)
        self.assertEqual(effects["dominance_gap"], -1)
        self.assertEqual(effects["interaction"], 2)
        self.assertEqual(reports.dominant_axis(effects), "capacity")

    def test_exact_seed_tests_and_holm(self):
        deltas = np.array([[1, 0], [1, 0], [1, 0]])
        np.testing.assert_allclose(bootstrap.sign_flip_pvalues(deltas), [.25, 1])
        rows = [dict(p_value_two_sided=p) for p in [.03, .01, .04]]
        bootstrap.adjust_holm(rows)
        np.testing.assert_allclose([r["p_holm"] for r in rows], [.06, .03, .06])
        self.assertEqual([r["significant_05"] for r in rows], [False, True, False])

    def test_complete_grid_labels_and_scores(self):
        seeds = [42, 123, 456]
        grid = pd.DataFrame(registry.diagnostic_jobs(seeds, registry.ALL_METHODS))
        grid["validation_bleu"], grid["validation_chrf"], grid["train_size"] = .5, 70, 8000
        for test in ("npd", "equinor"):
            for name in registry.PRIMARY_METRICS:
                grid[f"{test}_{name}"] = .5
        reports.check_grid(grid, seeds, required=registry.ALL_METHODS)
        grid["npd_chrf_pp"], grid["equinor_chrf_pp"] = 78, 70
        reports.check_grid(grid, seeds, required=registry.ALL_METHODS)
        self.assertIn("chrf_pp", reports.effect_table(grid, paired=True).metric.values)
        for broken in (grid.iloc[:48], grid.drop(columns="equinor_bleu"),
                       grid.assign(npd_chrf_pp=np.inf), grid.drop(columns="equinor_chrf_pp"),
                       grid.assign(npd_term_f1=np.nan), grid.assign(equinor_chrf=101)):
            with self.assertRaises(ValueError):
                reports.check_grid(broken, seeds, required=registry.ALL_METHODS)
        grid.loc[0, "capacity_value"] = "wrong"
        with self.assertRaisesRegex(ValueError, "capacity_value"):
            reports.check_grid(grid, seeds)

    def test_training_cost_excludes_export_and_refuses_unpaired_data(self):
        row = dict(method="bitfit", seed=42, train_size=8000, training_time_seconds=88)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            reports.training_cost(path, row.copy(), False)
            with self.assertRaises(FileNotFoundError):
                reports.training_cost(path, row, True)
            (path / "training").mkdir()
            cost = dict(status="completed", seed=42, train_samples=8000, steps=500, gpu_name="L40S",
                        train_validation_seconds=30, training_wall_seconds=40,
                        trainable_parameters=1, total_parameters=100, peak_allocated_memory_mib=420)
            (path / "training/cost.json").write_text(json.dumps(cost))
            reports.training_cost(path, row, True)
            self.assertEqual((row["training_time_seconds"], row["train_validation_seconds"]), (88, 30))
            self.assertEqual(row["trainable_percent"], 1)
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                reports.training_cost(path, dict(row, seed=456), True)
            df = pd.DataFrame([row, dict(row, seed=123, train_validation_seconds=None)])
            summary = reports.summarize_by_config(df, baseline=True)
            self.assertTrue(pd.isna(summary.iloc[0]["train_validation_seconds_mean"]))

    def test_full_ft_defaults_and_optional_comet(self):
        with patch.object(baselines, "run_job") as run:
            for method in ("full_ft", "zero_shot"):
                with patch("sys.argv", ["baseline", "--baseline", method]):
                    baselines.main()
            self.assertEqual([call.args[1]["seed"] for call in run.call_args_list], [42, 123, 456, 42])
            for name in ("m2m100", "opus"):
                with patch("sys.argv", ["baseline", "--baseline", "zero_shot", "--backbone", name]):
                    baselines.main()
                self.assertEqual(run.call_args.args[2], registry.BACKBONES[name].folder)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            seed = folder / "seed_42"
            seed.mkdir()
            (seed / "npd_predictions.json").write_text("[]")
            args = folder, "baseline", "full_ft", "full_ft", 42
            self.assertFalse(list(comet.test_files(*args, False)))
            with self.assertRaises(ValueError):
                list(comet.test_files(*args, True))
            (seed / "result.json").write_text("{}")
            with self.assertRaises(FileNotFoundError):
                list(comet.test_files(*args, True))

    def test_comet_counts_and_prediction_fingerprints(self):
        grid = pd.DataFrame(registry.diagnostic_jobs([42, 123, 456], ["lora"]))
        grid["npd_comet"] = [.8, None, None] * 4
        grid["train_validation_seconds"] = 10
        summary = reports.summarize_by_config(grid)
        self.assertTrue(summary.npd_comet_n.eq(1).all())
        self.assertTrue(summary.npd_comet_mean.isna().all())
        grid["npd_comet"] = [.7, .8, .9] * 4
        np.testing.assert_allclose(reports.summarize_by_config(grid).npd_comet_mean, .8)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            path.write_text(json.dumps([dict(source="oil", reference="olje", prediction="olje")]))
            task = dict(path=path, test="npd", method="lora", config_id="r8_alpha16", seed=42,
                        system_type="peft")
            evaluator = Mock()
            evaluator.compute_comet.return_value = dict(comet=.8, comet_std=0., comet_status="ok",
                                                        sentence_scores=[.8])
            row = comet.compute_comet_for_file(task, evaluator, {})
            comet.check_prediction(path, row)
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "changed"):
                comet.check_prediction(path, row)

    def test_document_and_cross_backbone_pairing(self):
        docs = [dict(source=str(i), reference="ref", metadata={"en_doc_id":key})
                for i, key in enumerate(("a", "b", "a"))]
        counts = np.asarray([[1, 3], [2, 1], [4, 5]])
        pooled = bootstrap.document_counts(docs, counts, docs)
        np.testing.assert_array_equal(pooled, [[5, 8], [2, 1]])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            bootstrap.document_counts(docs[::-1], counts, docs)

        draws = np.array([[.4], [.2], [.7], [.8]])
        models = {"nllb": {"interaction": draws}, "opus": {"interaction": draws - .1}}
        args = SimpleNamespace(unit="document", n_bootstrap=3, seed=42)
        row, = bootstrap.cross_effects(models, ["chrf"], "equinor", args, "v2")
        for key in ("delta", "ci_low", "ci_high"):
            self.assertAlmostEqual(row[key], .1)

    def test_robustness_checks_the_model_and_data(self):
        cfg = registry.read_config()
        model = registry.BACKBONES["opus"]
        record = dict(backbone=model.label, model_name=cfg["opus"]["pretrained"], baseline="zero_shot",
                      metadata=dict(model={**cfg["model"], **cfg["opus"]}, data=dict(test=dict(sha256="a"))))
        reports.check_record(record, model, cfg, {"test":"a"}, "job")
        with self.assertRaisesRegex(ValueError, "Different test"):
            reports.check_record(record, model, cfg, {"test":"b"}, "job")
        with self.assertRaisesRegex(ValueError, "backbone"):
            reports.check_record(record, registry.BACKBONES["m2m100"], cfg, None, "job")

    def test_input_checks_only_require_requested_splits(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cfg = dict(paths=dict(data_dir="."), experiment=dict(seeds=[42]),
                       data=dict(train="train.jsonl", val="val.json", test="missing.json"))
            (root / "train.jsonl").write_text('{}\n\n{}\n')
            (root / "val.json").write_text("[{}]")
            self.assertEqual(training_size(cfg, root), 2)
            check_inputs(cfg, project=root, subset_size=2)
            with self.assertRaises(FileNotFoundError):
                check_inputs(cfg, project=root, include_test=True)
            with self.assertRaisesRegex(ValueError, "training size"):
                check_inputs(cfg, project=root, subset_size=3)
            cfg["experiment"]["seeds"] = [42, 42]
            with self.assertRaisesRegex(ValueError, "distinct"):
                check_inputs(cfg, project=root)

    def test_bad_size_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "pairs.jsonl").write_text("{}\n\n{}\n")
            cfg = dict(paths=dict(data_dir=".", output_dir="outputs/lora/runs/check"),
                       data=dict(train="pairs.jsonl", val="pairs.jsonl"),
                       experiment=dict(seeds=[42], train_sizes=[3], gridsearch=dict(train_size=3)))
            (root / "config.yaml").write_text(yaml.safe_dump(cfg))
            for module in (scaling, grid):
                with patch.object(module, "PROJECT_ROOT", root), patch("sys.argv", ["experiment"]):
                    with self.assertRaises(ValueError):
                        module.main()
                self.assertFalse((root / "outputs").exists())

    def test_comparison_order_and_full_size(self):
        jobs = compare.build_jobs(2000, [123, 42])
        self.assertEqual(list(jobs), [(method, size, seed)
                                     for method in ("lora", "ft")
                                     for size in (1000, 2000) for seed in (123, 42)])
        self.assertEqual(jobs["ft", 2000, 42], Path("ft/sizefull_seed42"))
        for method in ("lora", "ft"):
            single = compare.build_jobs(2000, [123, 42], method)
            self.assertEqual(single, {job: path for job, path in jobs.items() if job[0] == method})
        for seeds in ([], [42, 42]):
            with self.assertRaises(ValueError):
                compare.build_jobs(2000, seeds)

    def test_comparison_rejects_invalid_times_before_writing_reports(self):
        row = dict(method="ft", data_size=100, seed=42, test_bleu=.6, test_chrf=78,
                   training_time_seconds=9, train_validation_seconds=5)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for key in ("training_time_seconds", "train_validation_seconds"):
                for value in (-1, float("inf"), float("nan"), None, True, "5"):
                    bad = dict(row, **{key: value})
                    with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                        compare.summarize_results([row, bad], folder, Mock())
            with self.assertRaisesRegex(ValueError, "training_time_seconds"):
                compare.summarize_results([{}], folder, Mock())
            self.assertEqual(list(folder.iterdir()), [])
            compare.check_training_times(dict(training_time_seconds=0), folder)

    def test_paired_summary_rejects_failed_and_missing_full_runs(self):
        cfg = dict(paths=dict(output_dir="outputs/lora/runs/check"), experiment=dict(seeds=[42]))
        with (tempfile.TemporaryDirectory() as work, patch.dict(os.environ, MT_OIL_OUTPUT_ROOT=work),
              patch.object(compare, "read_config", return_value=cfg), patch.object(compare, "get_logger"),
              patch.object(compare, "DataManager", side_effect=AssertionError),
              patch.object(compare, "BaseEvaluator", side_effect=AssertionError),
              patch("sys.argv", ["compare", "--summarize"])):
            raw = run_root(cfg) / "exp6_method_comparison/raw_runs"
            for method in ("lora", "ft"):
                for size, label in [(1000, "1000"), (1500, "full")]:
                    folder = raw / method / f"size{label}_seed42"
                    folder.mkdir(parents=True)
                    row = dict(method=method, data_size=size, seed=42, val_bleu=.61,
                               val_chrf=78, val_loss=.7, test_bleu=.6, test_chrf=77,
                               training_time_seconds=9)
                    (folder / "metrics.json").write_text(json.dumps(row))
            path = raw / "ft/sizefull_seed42/metrics.json"
            for key in ("training_time_seconds", "train_validation_seconds"):
                path.write_text(json.dumps(dict(row, **{key: -2})))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key) as error:
                    compare.main()
                self.assertIn(str(path), str(error.exception))
                self.assertFalse((raw.parent / "combined").exists())
            path.write_text(json.dumps(dict(row, failed=True)))
            with self.assertRaisesRegex(ValueError, "Missing"):
                compare.main()
            other = raw / "lora/sizefull_seed42/metrics.json"
            other.write_text('{"failed": true}')
            with self.assertRaisesRegex(ValueError, "full training size"):
                compare.main()
            self.assertFalse((raw.parent / "combined").exists())
            path.write_text(json.dumps(row))
            other.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Missing"):
                compare.main()
            other.write_text(json.dumps(dict(row, method="lora")))
            duplicate = raw / "ft/sizefull_seed42_retry_1/metrics.json"
            duplicate.parent.mkdir()
            duplicate.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                compare.main()
            self.assertFalse((raw.parent / "combined").exists())
            duplicate.write_text('{"failed": true}')
            compare.main()
            saved = raw.parent / "combined/comparison_results.json"
            self.assertEqual(len(json.loads(saved.read_text())), 4)

    def test_invalid_scores_never_enter_ranking(self):
        row = dict(trial=0, r=8, alpha=64, dropout=0, bleu=.6, chrf=78, loss=.7)
        for key, value in [("bleu", float("nan")), ("chrf", float("inf")),
                           ("chrf_pp", -1), ("chrf_pp", float("nan")), ("chrf_pp", 101),
                           ("loss", float("-inf")), ("bleu", 60), ("chrf", 101)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                check_scores({**row, key: value})
        with self.assertRaises(ValueError):
            check_scores(dict(val_bleu=.6, val_chrf=78), "val_", loss=True)

    def test_pareto_layers_pool_duplicates_and_keep_tradeoffs(self):
        rows = [dict(trial=i, r=r, alpha=64, dropout=0, bleu=b, chrf=c)
                for i, (r, b, c) in enumerate([(8, .7, 77), (8, .5, 77), (16, .55, 78),
                                               (32, .55, 77), (64, .5, 70)])]
        trials = pd.DataFrame(rows).rename(columns={
            "trial": "number", "r": "params_r", "alpha": "params_alpha",
            "dropout": "params_dropout", "bleu": "value", "chrf": "user_attrs_chrf",
        })
        trials["state"] = "COMPLETE"
        # A dominated candidate has the highest chrF++; it must stay off the shortlist.
        trials["user_attrs_chrf_pp"] = [70, 72, 60, 80, 99]
        study = SimpleNamespace(trials_dataframe=trials.copy)
        with tempfile.TemporaryDirectory() as work:
            stage1.summarize_results(study, Path(work), Mock(), 3)
            result = json.loads((Path(work) / "top_configs.json").read_text())
            trials.loc[0, "value"] = float("nan")
            with self.assertRaisesRegex(ValueError, "BLEU"):
                stage1.summarize_results(study, Path(work), Mock(), 3)
        self.assertEqual([(r["r"], r["pareto_layer"]) for r in result], [(8, 1), (16, 1), (32, 2)])
        self.assertEqual(result[0]["trials"], [0, 1])
        self.assertAlmostEqual(result[0]["bleu"], .6)
        self.assertEqual(result[0]["chrf_pp"], 71)

    def test_incomplete_or_duplicate_jobs(self):
        for jobs in [[1], [1, 1], [1, 2, 2], [1, 3]]:
            with self.assertRaises(ValueError):
                require_complete(jobs, [1, 2])

    def test_worker_waits_for_a_complete_config(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cfg = dict(paths=dict(output_dir="outputs/lora/runs/check"))
            folder = experiment_dir(cfg, "exp1", shared=True, project=root)
            partial = json.JSONDecodeError("still writing", "", 0)
            with patch("scripts.experiment.read_json", side_effect=[partial, cfg]), \
                    patch("scripts.experiment.time.sleep") as wait:
                self.assertEqual(experiment_dir(cfg, "exp1", shared=True, project=root), folder)
                wait.assert_called_once_with(0.1)
            with patch("scripts.experiment.read_json", side_effect=partial), \
                    patch("scripts.experiment.time.sleep"), self.assertRaisesRegex(RuntimeError, "Incomplete"):
                experiment_dir(cfg, "exp2", shared=True, project=root)
            self.assertFalse((folder.parent / "exp2").exists())

    def test_external_run_storage(self):
        with tempfile.TemporaryDirectory() as work:
            project = Path(work).resolve() / "code"
            results = project.parent / "mt_oil_no_runs"
            os.environ["MT_OIL_OUTPUT_ROOT"] = str(results)
            for family in ("lora", "peft"):
                cfg = dict(study=family, paths=dict(output_dir=f"outputs/{family}/runs/run_01"))
                folder = experiment_dir(cfg, "exp1", project=project)
                self.assertEqual(folder, results / family / "run_01/exp1")
                self.assertEqual(run_root(cfg, project), folder.parent)
                cfg["paths"]["output_dir"] = f"outputs/{family}/runs/.."
                with self.assertRaises(ValueError):
                    run_root(cfg, project)
            self.assertFalse(project.exists())

    def test_pelle_storage_and_revision(self):
        with tempfile.TemporaryDirectory() as work:
            project = Path(work).resolve() / "mt_oil_no"
            project.mkdir()
            results = project.parent / "mt_oil_no_runs/peft"
            revision = project / "REVISION"
            revision.write_text("a" * 40)
            cfg = dict(study="peft", paths=dict(output_dir="outputs/peft/runs/run_01"))
            with self.assertRaisesRegex(RuntimeError, "Pelle code and result"):
                experiment_dir(cfg, project=project)
            results.mkdir(parents=True)
            os.environ["MT_OIL_OUTPUT_ROOT"] = str(project.parent / "mt_oil_moe_runs")
            root = experiment_dir(cfg, project=project)
            self.assertEqual(root, results / "run_01")
            self.assertFalse((project / "outputs").exists())
            self.assertEqual(experiment_dir(cfg, "exp1", project=project), root / "exp1")
            revision.write_text("b" * 40)
            with self.assertRaisesRegex(RuntimeError, "release changed"):
                experiment_dir(cfg, "exp2", project=project)
            self.assertFalse((root / "exp2").exists())

    def test_pelle_git_pull_cannot_mix_commits(self):
        with tempfile.TemporaryDirectory() as work:
            project = Path(work).resolve() / "mt_oil_no"
            project.mkdir()
            (project / "REVISION").write_text("git\n")
            results = project.parent / "mt_oil_no_runs/lora"
            results.mkdir(parents=True)
            cfg = dict(paths=dict(output_dir="outputs/lora/runs/run_01"))
            with patch("scripts.experiment.subprocess.check_output", side_effect=["a" * 40, "b" * 40]):
                root = experiment_dir(cfg, project=project)
                self.assertEqual(root, results / "run_01")
                with self.assertRaisesRegex(RuntimeError, "release changed"):
                    experiment_dir(cfg, "exp2", project=project)
            self.assertEqual(json.loads((root / "config.json").read_text())["release_commit"], "a" * 40)
            self.assertFalse((root / "exp2").exists())

    def test_pelle_peft_requires_project_files_before_starting_a_job(self):
        with tempfile.TemporaryDirectory() as work:
            project = Path(work) / "mt_oil_no"
            project.mkdir()
            (project / "REVISION").write_text("git")
            shared = registry.read_shared_config()
            with patch.object(registry, "ROOT", project), patch.object(registry, "read_shared_config", return_value=shared):
                cfg = registry.read_config()
            self.assertEqual(cfg["evaluation"], dict(equinor=shared["peft"]["equinor_test"],
                                                     glossary=shared["peft"]["glossary"]))
            job = dict(method="zero_shot", seed=42)
            with patch.object(training, "ROOT", project), patch.object(training, "experiment_dir") as output:
                for name in cfg["evaluation"].values():
                    path = project / name
                    with self.assertRaises(FileNotFoundError) as error:
                        training.job_directory(cfg, job, registry.BASELINES)
                    self.assertEqual(error.exception.args[0], path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                    with self.assertRaisesRegex(ValueError, "Empty input"):
                        training.job_directory(cfg, job, registry.BASELINES)
                    path.write_text("fixture")
                output.assert_not_called()

    def test_study_isolation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cfg = {"paths": {"output_dir": "outputs/exp5_final_eval"}}
            with self.assertRaises(ValueError):
                run_root(cfg, root)
            cfg["paths"]["output_dir"] = "outputs/lora/runs/check"
            folder = experiment_dir(cfg, "exp1", project=root)
            with self.assertRaises(FileExistsError):
                experiment_dir(cfg, "exp1", project=root)
            self.assertEqual(folder, experiment_dir(cfg, "exp1", shared=True, project=root))
            cfg["seed"] = 1
            with self.assertRaises(RuntimeError):
                experiment_dir(cfg, "exp1", shared=True, project=root)

    def test_scaling_reports_both_scores_and_selects_by_bleu(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for seed, bleu, pp in [(42, .61, 70), (123, .58, 80)]:
                run = root / f"size_100/seed_{seed}"
                run.mkdir(parents=True)
                row = dict(data_size=100, seed=seed, val_bleu=bleu, val_chrf=78, val_chrf_pp=pp)
                (run / "metrics.json").write_text(json.dumps(row))
            scaling.summarize_results(root, [(100, 42), (100, 123)], None, logging.getLogger())
            output = root / "summaries"
            summary = pd.read_csv(output / "summary.csv").iloc[0]
            self.assertEqual((summary.val_chrf_mean, summary.val_chrf_pp_mean), (78, 75))
            self.assertAlmostEqual(summary.val_chrf_pp_std, 7.0711)
            self.assertEqual(json.loads((output / "best_model.json").read_text())["seed"], 42)

    def test_single_seed_has_blank_standard_deviation(self):
        row = dict(data_size=100, seed=42, val_bleu=.61, val_chrf=78.5)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            run = folder / "size_100/seed_42"
            run.mkdir(parents=True)
            (run / "metrics.json").write_text(json.dumps(row))
            scaling.summarize_results(folder, [(100, 42)], None, logging.getLogger())
            folder = folder / "summaries"
            summary = (folder / "summary.csv").read_text().splitlines()
            self.assertEqual(summary[1], "100,0.61,,78.5,")
            self.assertEqual(json.loads((folder / "results.json").read_text()), [row])

    def test_invalid_or_incomplete_metrics_never_create_a_summary(self):
        for module, name, job in [(scaling, "size_100/seed_42", (100, 42)),
                                  (grid, "r8_a64_d0.0", (8, 64, 0.0))]:
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                path = root / name / "metrics.json"
                path.parent.mkdir(parents=True)
                for content in ("{", '{"failed": true}', "{}"):
                    path.write_text(content)
                    with self.assertRaises((ValueError, KeyError)):
                        module.summarize_results(root, [job], None, logging.getLogger())
                    self.assertFalse((root / "summaries").exists())

    def test_resume_protects_reports_and_configuration(self):
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, MT_OIL_OUTPUT_ROOT=work):
            cfg = dict(paths=dict(output_dir="outputs/lora/runs/check"))
            for name, method in [("exp5_final_eval", None), ("exp6_method_comparison", "ft")]:
                files = ("all_results.csv",) if method is None else ("summary.csv",)
                folder = prepare_report(cfg, name, files, method=method, resume=False)
                with self.assertRaises(FileExistsError):
                    prepare_report(cfg, name, files, method=method, resume=False)
                with self.assertRaises(RuntimeError):
                    prepare_report(dict(cfg, changed=True), name, files, method=method, resume=True)
                self.assertEqual(prepare_report(cfg, name, files, method=method, resume=True), folder)
                path = folder / files[0]
                path.write_text("original")
                with self.assertRaises(FileExistsError):
                    prepare_report(cfg, name, files, method=method, resume=True)
                self.assertEqual(path.read_text(), "original")

    def test_grid_keeps_array_order(self):
        config = dict(r=[16, 8], alpha=[64, 32], dropout=[0.1, 0.0])
        jobs = grid.build_jobs({"experiment": {"gridsearch": config}})
        self.assertEqual(jobs, [
            (16, 64, 0.1), (16, 64, 0.0), (16, 32, 0.1), (16, 32, 0.0),
            (8, 64, 0.1), (8, 64, 0.0), (8, 32, 0.1), (8, 32, 0.0),
        ])

    def test_grid_rejects_failed_configuration_with_valid_scores(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root / "r8_a64_d0.0"
            path.mkdir()
            metrics = dict(config=dict(r=8, alpha=64, dropout=0.0), failed=True,
                           val_metrics=dict(bleu=.99, chrf=99, loss=.01))
            (path / "metrics.json").write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, "Missing"):
                grid.summarize_results(root, [(8, 64, 0.0)], None, logging.getLogger())
            self.assertFalse((root / "summaries").exists())

    def test_grid_distinguishes_missing_time_from_zero(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            jobs = [(8, 64, 0.0), (16, 64, 0.0)]
            for rank, alpha, dropout in jobs:
                folder = root / f"r{rank}_a{alpha}_d{dropout}"
                folder.mkdir()
                metrics = dict(config=dict(r=rank, alpha=alpha, dropout=dropout),
                               val_metrics=dict(bleu=.61, chrf=78, loss=.7))
                if rank == 16:
                    metrics["training_time"] = 0
                (folder / "metrics.json").write_text(json.dumps(metrics))
            grid.summarize_results(root, jobs, None, Mock())
            rows = json.loads((root / "summaries/results.json").read_text())
            times = {row["r"]: row["training_time_seconds"] for row in rows}
            self.assertEqual(times, {8: None, 16: 0})
            table = pd.read_csv(root / "summaries/results.csv", index_col="r", keep_default_na=False)
            self.assertEqual(table.loc[8, "training_time_seconds"], "")
            self.assertEqual(float(table.loc[16, "training_time_seconds"]), 0)

    def test_grid_keeps_first_sorted_path_on_tie(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            jobs = [(8, 64, 0.0), (16, 64, 0.0)]
            for rank, alpha, dropout in jobs:
                path = root / f"r{rank}_a{alpha}_d{dropout}"
                path.mkdir()
                metrics = dict(config=dict(r=rank, alpha=alpha, dropout=dropout),
                               val_metrics=dict(bleu=.61, chrf=78, loss=.7))
                (path / "metrics.json").write_text(json.dumps(metrics))
            grid.summarize_results(root, jobs, None, logging.getLogger())
            best = json.loads((root / "summaries/best_config.json").read_text())
            self.assertEqual(best["r"], 16)
            review = root / "review"
            review.mkdir()
            grid.summarize_results(review, jobs, root, logging.getLogger())
            for name in ("results.csv", "results.json", "best_config.json"):
                self.assertEqual((root / "summaries" / name).read_bytes(),
                                 (review / "archive_review" / name).read_bytes())

    def test_scaling_preserves_array_order_and_checks_sizes(self):
        cfg = {"experiment": {"train_sizes": [100, "full"], "seeds": [123, 42]}}
        with patch.object(scaling, "training_size", return_value=500):
            self.assertEqual(scaling.build_jobs(cfg), [(100, 123), (100, 42), (500, 123), (500, 42)])
            for invalid in [0, -1, 501, True, 100.5]:
                cfg["experiment"]["train_sizes"] = [100, invalid]
                with self.assertRaises(ValueError):
                    scaling.build_jobs(cfg)

    def test_scaling_failed_run_with_valid_scores_is_missing(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for seed in (42, 123):
                folder = root / "raw_runs/size_100" / f"seed_{seed}"
                folder.mkdir(parents=True)
                row = dict(data_size=100, seed=seed, val_bleu=.99 if seed == 123 else .6,
                           val_chrf=78, failed=seed == 123)
                (folder / "metrics.json").write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "Missing.*123"):
                scaling.summarize_results(root, [(100, 42), (100, 123)], None, logging.getLogger())
            self.assertFalse((root / "summaries").exists())

    def test_scaling_uses_validation_only(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for seed in [1, 2]:
                path = root / "raw_runs" / "size_100" / f"seed_{seed}"
                path.mkdir(parents=True)
                entry = dict(data_size=100, seed=seed, val_bleu=seed / 10,
                             val_chrf=70, test_bleu=1 - seed / 10)
                (path / "metrics.json").write_text(json.dumps(entry))
            scaling.summarize_results(root, [(100, 1), (100, 2)], None, logging.getLogger())
            rows = json.loads((root / "summaries/results.json").read_text())
            best = json.loads((root / "summaries/best_model.json").read_text())
            self.assertEqual(best["seed"], 2)
            self.assertNotIn("test_bleu", rows[0])

            # Reviewing an archive must produce the same tables in a separate folder.
            review = root / "review"
            review.mkdir()
            scaling.summarize_results(review, [(100, 1), (100, 2)], root / "raw_runs", logging.getLogger())
            for name in ("results.csv", "results.json", "summary.csv", "best_model.json"):
                self.assertEqual((root / "summaries" / name).read_bytes(),
                                 (review / "archive_review" / name).read_bytes())
            (root / "metrics.json").touch()
            with self.assertRaises(ValueError):
                metrics_files(root, "**/metrics.json")
