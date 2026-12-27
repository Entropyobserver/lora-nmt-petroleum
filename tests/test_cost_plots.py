import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
import pandas as pd

matplotlib.use("Agg")
plots = importlib.import_module("analysis.lora.07_cost_plots")


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame([
            dict(experiment=exp, method=method, status="completed", seed=seed,
                 device="cuda", gpu_name="test", train_samples=size,
                 train_validation_seconds=size / 2, test_bleu=.61, test_chrf=78,
                 val_bleu=.59, training_peak_mib=seed + 80, trainable_parameters=1000)
            for exp, methods in [(plots.SCALING, ["lora"]), (plots.COMPARISON, ["ft", "lora"])]
            for method in methods for size in (1000, 8000) for seed in (42, 123)
        ])
        self.sixth = self.rows[self.rows.experiment == plots.COMPARISON].copy()
        self.sixth["seconds"] = self.sixth.train_validation_seconds

    def test_new_cost_csv_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "quality_cost.csv"
            output = Path(work) / "plots"
            self.rows.to_csv(source, index=False)
            with patch.object(sys, "argv", ["plots", "--quality-cost", str(source), "--output-dir", str(output)]):
                plots.main()
                self.assertEqual(len(list(output.glob("*.png"))), 2)
                with self.assertRaises(FileExistsError):
                    plots.main()

    def test_unmatched_and_mixed_hardware(self):
        with self.assertRaises(ValueError):
            plots.validate(self.sixth.iloc[1:], comparison=True)
        self.sixth.loc[self.sixth.method == "ft", "gpu_name"] = "different"
        with self.assertRaises(ValueError):
            plots.validate(self.sixth, comparison=True)

    def test_both_chrf_panels_use_their_own_scores(self):
        fig = plots.plot_comparison(self.sixth.assign(test_chrf_pp=74), False)
        self.addCleanup(plots.plt.close, fig)
        self.assertEqual(len(fig.axes), 6)
        for ax, title, score in zip(fig.axes[1:3], ("Test chrF", "Test chrF++"), (78, 74)):
            self.assertEqual(ax.get_title(loc="left"), title)
            self.assertEqual(list(ax.lines[0].get_ydata()), [score, score])

    def test_peak_and_missing_memory(self):
        fig = plots.plot_comparison(self.sixth, False)
        self.addCleanup(plots.plt.close, fig)
        self.assertEqual(len(fig.axes), 4)
        self.assertEqual(list(fig.axes[2].lines[0].get_ydata()), [203, 203])
        self.sixth["training_peak_mib"] = float("nan")
        fig = plots.plot_comparison(self.sixth, False)
        self.addCleanup(plots.plt.close, fig)
        self.assertFalse(any("memory" in ax.get_title(loc="left") for ax in fig.axes))
