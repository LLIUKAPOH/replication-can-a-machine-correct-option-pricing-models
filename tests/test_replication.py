"""Synthetic controls for the paper branch. No WRDS inputs or real-data estimation."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from replication import heston, joint, preflight, report
from replication.data import CONTROLS, OPTIONS
from replication.inference import PRIMARY, adjust, bootstrap, inference
from replication.pricing_checks import lewis_reference
from replication.storage import read_json, write_json


class PaperMethods(unittest.TestCase):
    test_01_published_cells = staticmethod(preflight.check_reference)
    test_02_pair_separation = staticmethod(preflight.check_parity)
    test_03_scoring = staticmethod(preflight.check_metrics)
    test_04_paired_inference = staticmethod(preflight.check_inference)
    test_05_neural_gradients = staticmethod(preflight.check_gradients)
    test_06_fitted_weights_unchanged = staticmethod(preflight.check_training)
    test_07_carr_wu = staticmethod(preflight.check_cw)
    test_08_heston = staticmethod(preflight.check_heston)

    def test_09_high_volatility_wings(self):
        # Rounded generic coordinates and parameters close to two hard pilot regimes.
        # More COS modes on the original short interval did not remove the bias.
        x = np.array([[0.83356, 52 / 365], [0.95, 32 / 365], [1.04, 100 / 365], [1.4, 165 / 365]])
        carry = np.array([-0.0242, 0.01, 0.005, 0.015])
        for p in (
            np.array([0.07755, 0.04535, 33.21, 4.616, -0.81]),
            np.array([0.26, 0.041, 26.5, 6.15, -0.79]),
        ):
            oracle, _ = lewis_reference(x, carry, np.full(len(x), p[0]), p[1:], order=96)
            info = {}
            actual = heston.predict(x, carry, p, diagnostics=info)
            self.assertEqual(info["price_floor_rows"], 0)
            np.testing.assert_allclose(actual, oracle, atol=0.0001, rtol=0)

    def test_10_cached_prices_match_blocked_predictor(self):
        tau = np.repeat(np.array([25.0, 60.0, 180.0]) / 365, 200)
        x = np.column_stack((np.tile(np.linspace(0.94, 1.1, 200), 3), tau))
        p = np.array([0.04, 0.05, 3.0, 0.5, -0.6])
        carry = np.full(len(tau), -0.012)
        full = heston._Surface(x, carry, None, heston.DEFAULT_NODES, cache=True)
        self.assertIsNotNone(full.cached)
        fitted, _ = full.evaluate(p)
        predicted = heston.predict(x, carry, p)
        np.testing.assert_allclose(predicted, fitted, atol=1e-8, rtol=0)


def setup_spec(stage):
    return SimpleNamespace(
        stage=stage,
        inclusive=False,
        seed=42,
        profile="archive",
        scale="zscore",
        steps=1000,
        pilot=0,
        options=OPTIONS,
        controls=CONTROLS,
        inner=False,
        inner_control=False,
        parity="standard",
        timing="current",
        nodes=heston.DEFAULT_NODES,
        width_scale=heston.DEFAULT_WIDTH,
        heston_start="default",
        max_nfev=100,
    )


class PaperInference(unittest.TestCase):
    def test_bootstrap_keeps_pairs_and_counts(self):
        n = np.arange(1.0, 37.0)
        result = bootstrap(n, 9 * n, 4 * n, 3 * n, 2 * n)
        for key, expected in (("mse_pp2", 5.0), ("rmse_pp", 1.0), ("mae_pp", 1.0)):
            for bound in ("lo", "hi"):
                self.assertAlmostEqual(result[f"boot_{key}_{bound}"], expected)

    def test_conservative_adjustment(self):
        tests = [dict(p=0.04), dict(p=0.005)]
        adjust(tests, 4)
        np.testing.assert_allclose([r["holm_p"] for r in tests], [0.12, 0.02])
        self.assertFalse(tests[0]["reject_5pct"])
        self.assertTrue(tests[1]["reject_5pct"])

    def test_direction_and_degenerate_losses(self):
        cfg = setup_spec("panel")
        sample = {}
        for name in ("bs_nn3", "bs_nn3f", "heston_nn3", "heston_nn3f"):
            sample[name] = {}
            for i in range(375):
                loss = 4.0 + np.cos(i / 4) if name == "bs_nn3f" else 1.0
                sample[name][f"{i:04d}"] = dict(
                    n=1,
                    sse=loss,
                    sae=np.sqrt(loss),
                    origin="",
                    control_date=str(i),
                    ids_sha256="contracts",
                    target_sha256="target",
                )
        tests, diagnostics = inference(cfg, sample)
        self.assertEqual((len(tests), len(diagnostics)), (6, 2))
        primary = [r for r in tests if r["primary"]]
        self.assertEqual(len(primary), 2)
        self.assertTrue(primary[0]["reject_5pct"])
        self.assertFalse(primary[0]["alternative_better_5pct"])
        self.assertEqual(primary[1]["status"], "degenerate_hac")
        self.assertIsNone(primary[1]["p"])
        self.assertFalse(primary[0]["family_complete"])

    def test_joint_families_and_duplicate_guard(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            folders = []
            for stage, specs in PRIMARY.items():
                for h, a, b in specs:
                    folder = root / h
                    folder.mkdir()
                    folders.append(folder)
                    write_json(
                        folder / "settings.json",
                        dict(stage=stage, sha256={"code": "fixed"}, python="env", packages={}),
                    )
                    write_json(folder / "coverage.json", dict(default_design=True))
                    write_json(folder / "complete.json", dict(pilot=False))
                    report.table(
                        folder / "hypotheses.csv",
                        [
                            dict(
                                hypothesis=h,
                                baseline=a,
                                alternative=b,
                                family=stage,
                                p=0.001 * len(folders),
                                delta_mse=1.0,
                                primary=True,
                                lag=5,
                                status="ok",
                            )
                        ],
                    )
            joint.combine(folders, root / "merged")
            with (root / "merged/hypotheses_joint.csv").open() as f:
                rows = list(csv.DictReader(f))
            np.testing.assert_allclose(
                [float(r["holm_all_six_p"]) for r in rows],
                [0.006, 0.010, 0.012, 0.012, 0.012, 0.012],
            )
            np.testing.assert_allclose(
                [float(r["holm_p"]) for r in rows], [0.004, 0.006, 0.006, 0.006, 0.010, 0.010]
            )
            with self.assertRaises(ValueError):
                joint.combine([folders[0], folders[0]], root / "duplicated")
            write_json(folders[0] / "complete.json", dict(pilot=True))
            with self.assertRaises(ValueError):
                joint.combine(folders, root / "pilot")

    def test_aggregate_report_on_synthetic_calendar(self):
        cfg = setup_spec("surface")
        synthetic = []
        for i in range(877):
            models = {}
            for j, key in enumerate(("ahbs", "ahbs_nn3", "bs_nn3", "ahbs_nn1", "ahbs_nn5")):
                loss = (2 + 0.01 * j + np.sin(i / (j + 1))) ** 2
                n = 2 + i % 5
                models[key] = dict(
                    n=n,
                    sse=n * loss,
                    sae=n * np.sqrt(loss),
                    sum_error=n * np.sqrt(loss),
                    nonpositive=0,
                    ids_sha256="contracts",
                    target_sha256="target",
                )
            synthetic.append(
                dict(origin=f"{i:04d}", test=f"{i + 1:04d}", horizon=1, predictions=models)
            )
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            write_json(dest / "fake.json", dict(rows=synthetic))
            report.build(cfg, [dest / "fake.json"], dest)
            with (dest / "hypotheses.csv").open() as f:
                tests = list(csv.DictReader(f))
            self.assertEqual(len(tests), 12)
            self.assertEqual(sum(r["primary"] == "True" for r in tests), 4)
            self.assertTrue(read_json(dest / "coverage.json")["family_complete"])
            self.assertTrue((dest / "sensitivity.csv").is_file())


if __name__ == "__main__":
    unittest.main()
