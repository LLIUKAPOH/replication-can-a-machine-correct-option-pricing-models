"""Unit tests for masks, leakage, optimization and the two benchmark mixtures."""

import unittest
from dataclasses import replace

import numpy as np

from replication.data import Day, Quotes

from . import gate
from .fit import training_arrays
from .local import FEATURES, Query, design


def sample(k, iv, side, term, date="2017-07-03"):
    k, iv = np.array(k, float), np.array(iv, float)
    n = len(k)
    quotes = Quotes(
        np.arange(n), k + 1.0, k, np.array(side), np.ones(n), np.ones(n) + 0.5, np.array(term)
    )
    return Day(date, np.column_stack([98 / k, np.full(n, 0.2)]), iv, k, np.zeros(n), quotes)


class Interpolation(unittest.TestCase):
    def setUp(self):
        # Same strikes with wrong settlement, option type and expiry are deliberate.
        self.train = sample(
            [120, 100, 110, 110, 110], [30, 10, 99, 80, 90], [1, 1, 1, -1, 1], [0, 0, 1, 0, 2]
        )
        self.hidden = sample(
            [105, 115, 125, 95, 105, 115], [12] * 6, [1, 1, 1, 1, -1, 1], [0, 0, 0, 0, 0, 2]
        )
        self.volume = np.array([24, 3, 30, 100, 10])
        self.nn = np.full(6, 22.0)

    def get(self, hidden):
        return design(self.train, self.volume, Query.from_day(hidden), self.nn)

    def test_asymmetric_bracket_and_fallback(self):
        d = self.get(self.hidden)
        np.testing.assert_array_equal(d.covered, [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(d.local, [15, 25, 22, 22, 22, 22])
        np.testing.assert_array_equal(d.gap, [20, 20, 0, 0, 0, 0])
        np.testing.assert_allclose(d.x[:, 4], np.log(10))
        np.testing.assert_allclose(d.x[:, 5], np.log(0.4))
        np.testing.assert_allclose(d.mixture(0), d.local)
        np.testing.assert_allclose(d.mixture(1), self.nn)
        np.testing.assert_allclose(d.mixture([0.5, 0.25]), [18.5, 24.25, 22, 22, 22, 22])
        with self.assertRaises(ValueError):
            d.mixture(1.1)

    def test_hidden_prices_are_inaccessible(self):
        old = self.get(self.hidden)
        bad = np.full(6, np.nan)
        new = self.get(
            replace(
                self.hidden,
                y=bad,
                quotes=replace(self.hidden.quotes, bid=bad, ask=bad, stock_pv=bad, strike_pv=bad),
            )
        )
        np.testing.assert_array_equal(new.x, old.x)
        np.testing.assert_array_equal(new.local, old.local)

    def test_calendar_barrier(self):
        with self.assertRaises(ValueError):
            self.get(replace(self.hidden, date="2017-07-05"))
        rows = [(replace(self.hidden, date="2018-01-02"), self.get(self.hidden), {})]
        with self.assertRaises(ValueError):
            training_arrays(rows)

    def test_empty_coverage(self):
        d = self.get(replace(self.hidden, quotes=replace(self.hidden.quotes, term=np.full(6, 8))))
        self.assertEqual(d.x.shape, (0, len(FEATURES)))
        np.testing.assert_array_equal(d.mixture(np.empty(0)), self.nn)


class Optimization(unittest.TestCase):
    def test_fixed(self):
        nn = np.array([2.0, 4.0])
        linear = np.zeros(2)
        for a in (-1.0, 0.3, 2.0):
            self.assertAlmostEqual(gate.constant_weight(nn, linear, a * nn), np.clip(a, 0, 1))
        self.assertEqual(gate.constant_weight(nn, nn, nn), 0.5)

    def test_gradient(self):
        rng = np.random.default_rng(300)
        x = rng.standard_normal((80, len(FEATURES)))
        delta, err = rng.normal(size=(2, 80))
        theta = gate.initialize(x.shape[1], 0.4)
        args = x, delta, err, err @ err
        _, grad = gate.loss_grad(theta, *args)
        h = 1.0e-5
        for j in range(len(theta)):
            step = np.zeros_like(theta)
            step[j] = h
            numeric = (
                gate.loss_grad(theta + step, *args)[0] - gate.loss_grad(theta - step, *args)[0]
            ) / (2 * h)
            self.assertAlmostEqual(grad[j], numeric, places=7)

    def test_learns_switch_on_new_data(self):
        x = np.random.default_rng(99).normal(size=(1400, len(FEATURES)))
        nn, lin = np.full(len(x), 20.0), np.full(len(x), 10.0)
        y = np.where(x[:, 0] > 0, nn, lin)
        g = gate.fit(x[:1000], nn[:1000], lin[:1000], y[:1000])
        w = g.weights(x[1000:])
        self.assertTrue(np.all((w >= 0) & (w <= 1)))
        self.assertLess(np.mean((10 + 10 * w - y[1000:]) ** 2), 3.0)


if __name__ == "__main__":
    unittest.main()
