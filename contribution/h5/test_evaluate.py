"""Test date-level inference, subgroup coverage and holdout boundaries."""

import unittest
from datetime import date, timedelta

import numpy as np

from .evaluate import BASES, PREDICTORS, evaluate_day
from .evaluate import tests as infer
from .gate import Gate, initialize
from .local import FEATURES, Query, design
from .test_gate import sample


class Holdout(unittest.TestCase):
    def test_mask_and_common_fallback(self):
        s = "2018-03-02"
        t = sample([100, 120], [10, 20], [1, 1], [0, 0], s)
        h = sample([105, 125], [12, 18], [1, 1], [0, 0], s)
        d = design(t, np.ones(2), Query.from_day(h), np.full(2, 15.0))
        dim = len(FEATURES)
        m = Gate(np.zeros(dim), np.ones(dim), initialize(dim, 0.3), 0.3, {})
        scores = {scope: r for scope, r, w in evaluate_day(h, d, m, m)}
        self.assertEqual(set(scores["all"]), set(PREDICTORS))
        self.assertEqual(scores["paired"]["linear"]["n"], 1)
        for key in PREDICTORS:
            self.assertEqual(scores["no_pair"][key]["sse"], 9.0)
        h.date = "2017-01-01"
        with self.assertRaises(ValueError):
            list(evaluate_day(h, d, m, m))

    def test_direction_and_correction(self):
        rng = np.random.default_rng(22)
        dates = [str(date(2018, 1, 2) + timedelta(days=i)) for i in range(375)]
        cases = []
        for x in rng.normal(1.0, 0.5, len(dates)):
            row = {k: dict(sse=10.0 + x, sae=6.0, n=10) for k in BASES}
            row["adaptive"] = dict(sse=10.0, sae=5.0, n=10)
            cases.append(row)
        t, _ = infer(cases, "adaptive", dates, "all")
        self.assertTrue(all(r["supports_gain"] and r["holm_p"] >= r["p"] for r in t))
        cases[-1]["linear"]["n"] = 1
        with self.assertRaises(ValueError):
            infer(cases, "adaptive", dates, "all")


if __name__ == "__main__":
    unittest.main()
