"""Integration checks for publication figures using synthetic scores only."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts import report_experiment as report


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rows = []
        for model in report.MODELS:
            for rank in [0, *report.RANKS]:
                rows.append(dict(model=model, rank=rank, rouge_l=.1255, bertscore_f1=.8,
                                 faithfulness=.81 if rank else .54, faithfulness_n=5,
                                 deferral_success_n=3 if rank else 2, deferral_scored_n=5,
                                 deferral_success_rate=.6 if rank else .4, best_epoch=1, last_epoch=2,
                                 best_eval_loss=1.3, trainable_params=64, train_time_sec=120,
                                 peak_gpu_memory_gb=3.5))
        self.val = pd.DataFrame(rows)
        self.val.to_csv(self.root / "val.csv", index=False)

    def call(self, *inputs):
        return subprocess.run([sys.executable, report.__file__, "--validation", self.root / "val.csv",
                               "--out", self.root / "report", *inputs], capture_output=True, text=True)

    def test_complete(self):
        tuned = self.val[self.val["rank"] > 0]
        spectrum = tuned[["model", "rank"]].assign(k90_median=2, spectral_entropy_median=1)
        spectrum.to_csv(self.root / "spectrum.csv", index=False)
        pd.DataFrame({"lambda": [0, .25, .5, .75, 1], "validation_loss": [1.9, 1.6, 1.4, 1.3, 1.2],
                      "target_tokens": [25] * 5}).to_csv(self.root / "scale.csv", index=False)
        matrix = []
        for stage in ["before", "after"]:
            for expected in report.BEHAVIORS[:3]:
                for actual in report.BEHAVIORS:
                    value = int(expected == actual)
                    matrix.append(dict(stage=stage, expected_behavior=expected, actual_behavior=actual,
                                       count=value, expected_total=1, row_rate=value))
        pd.DataFrame(matrix).to_csv(self.root / "matrix.csv", index=False)
        test = self.val.iloc[[0, 2]].copy()
        test["deferral_success_n"] = 0
        test["deferral_scored_n"] = 0
        test["deferral_success_rate"] = float("nan")
        test.to_csv(self.root / "test.csv", index=False)
        result = self.call("--test", self.root / "test.csv", "--spectrum", self.root / "spectrum.csv",
                           "--scale", self.root / "scale.csv", "--confusion", self.root / "matrix.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.root / "report"
        costs = pd.read_csv(out / "training_cost.csv")
        self.assertEqual(len(costs), 6)
        self.assertTrue(costs.mean_minutes_per_epoch.eq(1).all())
        changes = pd.read_csv(out / "validation_aggregate_changes.csv")
        self.assertAlmostEqual(changes.delta_deferral_pp.iat[0], 20)
        scores = pd.read_csv(out / "test_scores.csv", dtype=str)
        self.assertEqual(list(scores["Faithfulness"]), ["0.540", "0.810"])
        self.assertEqual(list(scores["Deferral success"]), ["N/A (0/0)"] * 2)
        for name in ("training_cost_vs_faithfulness", "rank_spectrum_and_faithfulness",
                     "adapter_scale_loss", "behavior_before_after"):
            self.assertEqual((out / f"{name}.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_mixed_test_model_rejected_without_partial_report(self):
        self.val.iloc[[0, 5]].to_csv(self.root / "test.csv", index=False)
        result = self.call("--test", self.root / "test.csv")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model–rank", result.stderr)
        self.assertFalse((self.root / "report").exists())


if __name__ == "__main__":
    unittest.main()
