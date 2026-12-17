"""Tests for holdout isolation and the one documented structural retry."""

import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from contribution.parity.__main__ import summarize
from replication import baselines
from replication.data import FEATURES, Day
from replication.panel import fit
from replication.storage import read_json


def toy_panel(scale):
    """Vary the outcomes, coordinates and controls only after the cutoff."""
    rng = np.random.default_rng(71)
    days = []
    for start, size, factor in ((date(2016, 1, 4), 503, 1), (date(2018, 1, 2), 375, scale)):
        for i in range(size):
            x = rng.uniform([0.88, 0.1], [1.2, 0.5], size=(2, 2)) * factor
            y = rng.uniform(12, 30, size=2) * factor
            days.append(
                Day(str(start + timedelta(days=i)), x, y, np.array([100, 105]), np.zeros(2))
            )
    controls = rng.normal(size=(878, len(FEATURES)))
    controls[503:] *= scale
    return days, (controls, np.full(878, 0.04), np.zeros(878, dtype=bool))


class Boundaries(unittest.TestCase):
    def test_panel_training_is_invariant_to_future_data(self):
        cfg = SimpleNamespace(
            controls=None,
            timing="current",
            pilot=0,
            steps=5,
            models=["bs"],
            extra=[],
            importance=True,
            scale="zscore",
            seed=42,
            profile="archive",
        )

        def parameters(scale):
            days, signals = toy_panel(scale)
            with (
                TemporaryDirectory() as out,
                patch.object(fit, "read_controls", return_value=signals),
                patch.object(fit, "daily_scores", return_value=[]),
                redirect_stdout(StringIO()),
            ):
                files = fit.run(cfg, days, Path(out))
                records = [read_json(f) for f in files]
            self.assertEqual(len(records), 3)
            for r in records:
                self.assertEqual((r["train_n"], r["test_n"]), (1006, 750))
            return records[0]["calibration"], [
                r["training"]["parameter_sha256"] for r in records[1:]
            ]

        self.assertEqual(parameters(1), parameters(3))

    def test_retry_cannot_select_on_test_performance(self):
        cfg = SimpleNamespace(max_nfev=100)
        day = SimpleNamespace(date="2016-06-23", x=None, y=None)
        err = ArithmeticError("The maximum number of function evaluations is exceeded.")
        with patch.object(baselines, "cw_fit", side_effect=[err, (None, {"nfev": 166})]) as solver:
            _, info = baselines.daily("cw", day, cfg)
            self.assertEqual([call.args[2] for call in solver.call_args_list], [100, 300])
            self.assertTrue(info["review_required"])
        day.date = "2016-06-24"
        with patch.object(baselines, "cw_fit", side_effect=err) as solver:
            with self.assertRaises(ArithmeticError):
                baselines.daily("cw", day, cfg)
            self.assertEqual(solver.call_count, 1)

    def test_parity_audit(self):
        report = summarize(Path(__file__).resolve().parents[1] / "results")
        self.assertEqual((report["days"], report["n"]), (878, 523670))
        self.assertAlmostEqual(report["relative_change_pct"], 0.35095093688, places=8)


if __name__ == "__main__":
    unittest.main()
