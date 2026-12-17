"""Synthetic and aggregate tests. No private SPX observations are required."""

import csv
import json
import math
import unittest
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from contribution.persistence.fit import evaluate, quadratic
from contribution.persistence.inference import paired_test, summarize
from contribution.persistence.network import initialize, objective, scaled_cg
from data_tools.prepare_options import implied_volatility

ROOT = Path(__file__).resolve().parents[1]


class PricingTests(unittest.TestCase):
    def test_known_vols_round_trip_for_calls_and_puts(self):
        vol = np.array([0.17, 0.26, 0.35, 0.47])
        spot = 100 * np.ones(4)
        strike = np.array([102.0, 115.0, 98.0, 79.0])
        tau = np.array([0.2, 0.5, 0.4, 0.4])
        sig = vol * np.sqrt(tau)
        d1 = np.log(spot / strike) / sig + sig / 2
        sign = np.array([1.0, 1.0, -1.0, -1.0])
        price = sign * (spot * ndtr(sign * d1) - strike * ndtr(sign * (d1 - sig)))
        got = implied_volatility(
            dict(stock_pv=spot, strike_pv=strike, mid=price, tau=tau, is_call=sign == 1)
        )
        np.testing.assert_allclose(got, vol, atol=1e-11, rtol=0)

    def test_design_matrix_has_the_interaction(self):
        np.testing.assert_allclose(
            quadratic(np.array([[1.2, 0.4]])), [[1.0, 1.2, 1.44, 0.4, 0.16, 0.48]]
        )

    def test_backprop_matches_a_finite_difference(self):
        rng = np.random.default_rng(91)
        params = initialize(rng)
        x, y = rng.normal(size=(19, 2)), rng.normal(size=19)
        loss, grad = objective(params, x, y)
        for _ in range(4):
            d = rng.normal(size=params.shape)
            step = 1e-6
            numeric = (
                objective(params + step * d, x, y)[0] - objective(params - step * d, x, y)[0]
            ) / (2 * step)
            self.assertAlmostEqual(numeric, float(grad @ d), places=7)
        fitted = scaled_cg(lambda p: objective(p, x, y), params, 30)
        self.assertLess(objective(fitted, x, y)[0], loss)


class InformationTests(unittest.TestCase):
    @staticmethod
    def day(date="2018-03-02", spot=100, dte_shift=0):
        k = np.arange(65, 165, 5, dtype=float)
        x = np.column_stack([spot / k, (np.tile([30, 45, 60, 100, 120], 4) - dte_shift) / 365])
        return date, np.arange(len(k)), x, 12 + 9 * (x[:, 0] - 1) ** 2 + np.sin(k), k

    def test_matched_forecast_does_not_use_the_target_spot(self):
        train = self.day()
        target = self.day("2018-03-05", 102, 3)
        other = self.day("2018-03-05", 96, 3)
        changed_spot = (*other[:3], target[3], target[4])

        def matched(day):
            return evaluate((train, [(1, day)], 42, 30))[1]

        a, b = matched(target), matched(changed_spot)
        for key in ("ahbs", "nn3", "persistence"):
            self.assertAlmostEqual(a[key], b[key], places=12)
        self.assertNotAlmostEqual(a["nn3_target_spot"], b["nn3_target_spot"])


class InferenceTests(unittest.TestCase):
    def test_ratio_and_hac_against_explicit_kernel(self):
        n = np.array([4, 7, 5, 1, 2, 6, 9, 2])
        a = np.array([0.1, 0.3, 0.4, 0.9, 0.3, 0.7, 0.8, 0.1])
        b = np.array([0.4, 0.2, 0.3, 0.7, 0.1, 0.2, 0.4, 0.9])
        obs = paired_test(a, b, n, 3)
        delta = sum(a - b) / sum(n)
        residual = a - b - delta * n
        t = np.arange(len(n))
        kernel = np.maximum(1 - np.abs(t[:, None] - t) / 4, 0)
        se = math.sqrt(residual @ kernel @ residual) / sum(n)
        self.assertAlmostEqual(obs["delta_mse"], delta)
        self.assertAlmostEqual(obs["se"], se)
        self.assertAlmostEqual(obs["p"], math.erfc(abs(delta / se) / math.sqrt(2)))
        with self.assertRaises(ValueError):
            paired_test(a, b, n, len(n))

    def test_saved_aggregates_and_temporal_order(self):
        folder = ROOT / "results/contribution/persistence/strict_42"
        with (folder / "daily_sse.csv").open() as f:
            rows = list(csv.DictReader(f))
        summary = json.loads((folder / "summary.json").read_text())
        for sample, count, stored in [
            ("surface", 1265938, summary["surface"][0]),
            ("matched", 875333, summary["matched"]),
        ]:
            item = summarize(rows, sample, 1)
            self.assertEqual((item["days"], item["option_days"]), (877, count))
            rmse = item["ivrmse_pp"]
            self.assertAlmostEqual(
                rmse[item["baseline"]] ** 2 - rmse["nn3"] ** 2, item["primary"]["delta_mse"]
            )
            for key in ("z", "p", "se"):
                self.assertAlmostEqual(item["primary"][key], stored["primary"][key])
        self.assertGreater(summary["matched"]["primary"]["p_holm"], 0.05)
        self.assertLess(summary["surface"][0]["primary"]["p_holm"], 0.05)
        with self.assertRaises(ValueError):
            summarize(rows + rows, "matched", 1)

    def test_table1_reconciles(self):
        with (ROOT / "results/data/table1_counts.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        for key, total in [("strict_n", 1267194), ("at_boundary", 4160), ("paper_n", 1267191)]:
            self.assertEqual(sum(int(r[key]) for r in rows), total)
        self.assertEqual(sum(int(r["strict_minus_paper"]) == 0 for r in rows), 9)


if __name__ == "__main__":
    unittest.main()
