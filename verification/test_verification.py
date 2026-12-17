"""Tests for the stand-alone audit. No model libraries or credentials are needed."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from verification.__main__ import run
from verification.inference import holm, paired
from verification.samples import Loss, compare, rows


class InferenceChecks(unittest.TestCase):
    def test_hac_against_bartlett_double_sum(self):
        counts = [2, 5, 3, 1, 7, 2, 6]
        differences = [3.0, 2.0, -2.0, 4.0, -1.0, 2.0, 1.0]
        a = {i: Loss(n, 10.0 + differences[i], 3.0) for i, n in enumerate(counts)}
        b = {i: Loss(n, 10.0, 1.0) for i, n in enumerate(counts)}
        delta = sum(differences) / sum(counts)
        scores = [x - n * delta for x, n in zip(differences, counts)]
        for lag in (0, 1, 3, 5):
            variance = sum(
                x * y * max(0.0, 1.0 - abs(i - j) / (lag + 1))
                for i, x in enumerate(scores)
                for j, y in enumerate(scores)
            )
            result = paired(a, b, lag)
            self.assertAlmostEqual(result["delta_mse"], delta)
            self.assertAlmostEqual(result["se"], math.sqrt(variance) / sum(counts))
            self.assertAlmostEqual(result["z"], delta / result["se"])

    def test_same_total_different_dates_rejected(self):
        left = {"d1": Loss(3, 1.0, 1.0), "d2": Loss(5, 2.0, 1.0)}
        right = {"d1": Loss(5, 2.0, 1.0), "d2": Loss(3, 3.0, 1.0)}
        with self.assertRaisesRegex(ValueError, "daily counts"):
            paired(left, right, lag=1)

    def test_holm_is_monotone_and_capped(self):
        adjusted = holm({"a": 0.03, "b": 0.02, "c": 0.96, "d": 0.8})
        for key, value in {"a": 0.09, "b": 0.08, "c": 1.0, "d": 1.0}.items():
            self.assertAlmostEqual(adjusted[key], value)
        self.assertEqual(holm({"a": 0.4, "b": 0.41}), {"a": 0.8, "b": 0.8})

    def test_tiny_p_values_cannot_be_replaced_with_zero(self):
        with self.assertRaises(ValueError):
            compare({"p": "0"}, p=1.2e-180)

    def test_source_protected(self):
        source = Path("results")
        with self.assertRaises(ValueError):
            run(source, source / "replication" / "depth")

    def test_archived_results(self):
        source = Path(__file__).resolve().parents[1] / "results"
        with TemporaryDirectory() as directory:
            target = Path(directory)
            run(source, target)
            manifest = json.loads((target / "checks.json").read_text(encoding="utf8"))
            self.assertFalse(manifest["h5_supported"])
            self.assertEqual(manifest["paired_h5_quotes"], 257432)
            self.assertEqual(len(list(rows(target / "paper_cells.csv"))), 280)
            tests = {r["hypothesis"]: r for r in rows(target / "primary_verified.csv")}
            self.assertEqual(len(tests), 9)
            self.assertLess(float(tests["H4_Heston"]["holm_p"]), 0.05)
            self.assertGreater(float(tests["H4_Heston"]["holm_all_six_p"]), 0.05)
            self.assertEqual(tests["H5_linear"]["supports_gain"], "False")
