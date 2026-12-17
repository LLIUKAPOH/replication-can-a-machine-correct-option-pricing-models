"""Synthetic checks for the option models and separation of the two samples."""

from types import SimpleNamespace

import duckdb
import numpy as np

from data_tools.prepare_options import create_pairs, pair_coverage

from . import baselines, network
from .data import Day, Quotes
from .inference import adjust, paired_arrays, paired_test, stationary_indices
from .metrics import characteristics, price_from_iv, score, strike_checks
from .panel import date_weights
from .pricing_checks import check_cw, check_heston
from .reference import benchmark
from .report import loss_summary
from .surface import fit_split, split_training


def check_gradients():
    rng = np.random.default_rng(27)
    for depth in range(1, 6):
        for k in (2, 10):
            dims = network.dimensions(k, depth)
            p = network.initialize(dims, 23)
            x = rng.normal(size=(19, k))
            y = rng.normal(size=19)
            w = date_weights([3, 5, 11])
            d = rng.normal(size=p.shape)
            d /= np.linalg.norm(d)
            h = 1e-5
            value, grad = network.objective(p, dims, x, y, w)
            up, _ = network.objective(p + h * d, dims, x, y, w)
            down, _ = network.objective(p - h * d, dims, x, y, w)
            np.testing.assert_allclose(grad @ d, (up - down) / (2 * h), rtol=2e-5, atol=1e-8)
            err = (network.forward(list(network.layers(p, dims)), x)[0] - y) ** 2
            target = np.mean([err[:3].mean(), err[3:8].mean(), err[8:].mean()])
            np.testing.assert_allclose(value, target, atol=1e-12)


def check_training():
    rng = np.random.default_rng(17)
    x = rng.uniform([0.9, 0.06], [1.4, 0.55], size=(97, 2))
    y = 16 + 14 * (x[:, 0] - 1) ** 2 + np.sin(12 * x[:, 1])
    cfg = SimpleNamespace(
        profile="legacy",
        steps=8,
        scale="zscore",
        seed=42,
        inner=False,
        inner_control=False,
        spline=False,
        models=["bs", "ahbs"],
        depths=[3],
    )
    direct = network.fit(x, y, 3, cfg, 42)
    centered = network.fit(x, y - y.mean(), 3, cfg, 42)
    np.testing.assert_allclose(direct(x), y.mean() + centered(x), atol=1e-5, rtol=1e-6)
    train = Day("2017-02-01", x, y, 100 / x[:, 0], np.zeros(len(y)))
    test = Day("2017-02-02", x.copy(), y.copy(), train.strike, train.carry)
    for profile in ("legacy", "archive"):
        cfg.profile = profile
        _, first = fit_split(train, [(1, test)], cfg)
        test.y[:] += 30
        test.x[:, 0] *= 0.95
        _, second = fit_split(train, [(1, test)], cfg)
        if first != second or not first["ahbs_nn3"]["parameter_sha256"]:
            raise AssertionError("Test data changed fitted parameters or optimizer history")
    cfg.inner = True
    _, validated = fit_split(train, [(1, test)], cfg)
    cfg.inner, cfg.inner_control = False, True
    _, control = fit_split(train, [(1, test)], cfg)
    if validated["ahbs"] != control["ahbs"] or validated["train_n"] != control["train_n"]:
        raise AssertionError("Unmatched inner-sample comparison")
    inner, valid = split_training(train, 42, True)
    if np.intersect1d(inner.strike, valid.strike).size:
        raise AssertionError("Validation and training rows overlap")


def check_parity():
    with duckdb.connect() as db:
        db.execute("""
            create temp table quotes as
            select date '2017-01-02' as date, date '2017-02-03' as exdate,
                   0 as am_settlement, 105.0 as spx_close, 0.0 as r, 32/365.0 as tau,
                   strike, 105./strike as moneyness, cp_flag, mid, 1 as volume
            from (values (100,'C',6.),(100,'P',1.),(105,'C',2.),(105,'P',2.),
                         (110,'C',1.),(110,'P',6.)) t(strike,cp_flag,mid)
        """)

        def discounted_spot(tens):
            db.execute("drop table if exists pairs")
            create_pairs(db, tens)
            return db.execute("select stock_pv from pairs").fetchone()[0]

        original = discounted_spot(False)
        restricted = discounted_spot(True)
        db.execute("update quotes set mid=3 where strike=105 and cp_flag='C'")
        if original == discounted_spot(False) or restricted != discounted_spot(True):
            raise AssertionError("A held quote must affect only the unrestricted curve")
        db.execute("delete from quotes where cp_flag='P'")
        db.execute("drop table pairs")
        create_pairs(db, True)
        missing = pair_coverage(db, None)["strict"]
        if missing["missing_terms_dropped"] != 1 or missing["missing_quotes_dropped"] != 2:
            raise AssertionError("Missing parity legs were not accounted for")


def check_metrics():
    sample = Day(
        "2017-02-01",
        np.array([[1.0, 0.1], [1.06, 0.1], [0.95, 0.1], [1.0, 0.4]]),
        np.array([20.0, 25.0, 17.0, 18.0]),
        np.array([100.0, 95.0, 105.0, 100.0]),
        np.array([0.02, 0.02, 0.02, 0.05]),
    )
    predicted = sample.y + np.array([1.0, -2.0, 0.0, 3.0])
    result = score(sample, predicted, True)
    np.testing.assert_allclose(
        [result["sse"], result["sae"], result["sum_error"]], [14.0, 6.0, 2.0]
    )
    np.testing.assert_allclose(result["groups"]["short"]["sae"], 3.0)
    pairs = characteristics(sample, predicted)
    np.testing.assert_allclose(
        [pairs["level"]["observed"], pairs["term"]["predicted"], pairs["skew"]["observed"]],
        [20.0, 0.0, 8.0],
    )
    if pairs["skew_term"]["observed"] is not None:
        raise AssertionError("Missing long-term wing silently imputed")
    other = dict(n=1, sse=1.0, sae=1.0, sum_error=-1.0)
    summary = loss_summary([result, other])
    np.testing.assert_allclose(
        [
            summary["rmse_pp"],
            summary["mae_pp"],
            summary["bias_pred_minus_market_pp"],
            summary["equal_day_rmse_pp"],
        ],
        [np.sqrt(3.0), 1.4, 0.2, 1.5],
    )
    np.testing.assert_allclose(
        baselines.origin_carry(sample, np.array([0.02, 0.25, 0.55])), [0.02, 0.035, 0.05]
    )
    k = np.array([100.0, 105.0, 115.0])
    call = Day(
        "2017-02-01",
        np.column_stack((100 / k, np.full(3, 0.2))),
        np.full(3, 20.0),
        k,
        np.zeros(3),
        Quotes(
            np.arange(3), np.full(3, 100.0), k, np.ones(3), np.zeros(3), np.zeros(3), np.ones(3)
        ),
    )
    mid = price_from_iv(call, call.y)
    call.quotes.bid, call.quotes.ask = mid - 0.01, mid + 0.01
    exact = score(call, call.y)
    if exact["inside"] != 3 or exact["convexity_violations"] or exact["monotonicity_violations"]:
        raise AssertionError("Incorrect strike diagnostics for constant volatility")
    bad = strike_checks(call, np.array([4.0, 5.0, 1.0]))
    if bad["monotonicity_violations"] != 1 or bad["convexity_violations"] != 1:
        raise AssertionError("Deliberate slope violations missed")
    broken = score(call, np.array([20.0, 0.0, 20.0]))
    if broken["price_n"] != 2 or loss_summary([broken])["price_mae_points"] is not None:
        raise AssertionError("Invalid forecast created a misleading price comparison")


def check_inference():
    x, y, n = (
        np.array([2.0, 8.0, 1.0, 3.0]),
        np.array([1.0, 3.0, 3.0, 1.0]),
        np.array([1.0, 3.0, 2.0, 2.0]),
    )
    value = paired_test(x, y, n, 1)
    delta = (x - y).sum() / n.sum()
    impact = (x - y - n * delta) / n.mean()
    kernel = np.maximum(0.0, 1.0 - np.abs(np.subtract.outer(np.arange(4), np.arange(4))) / 2)
    np.testing.assert_allclose(
        [value["delta_mse"], value["se"]], [delta, np.sqrt(impact @ kernel @ impact) / len(n)]
    )
    ids = stationary_indices(7, 10, 1, 13)
    if ids.shape != (10, 7) or np.any((ids < 0) | (ids >= 7)):
        raise AssertionError("Invalid bootstrap dates")
    record = dict(
        n=3, sse=1.0, sae=1.0, target_sha256="same", origin="t", control_date="", ids_sha256="a"
    )
    try:
        paired_arrays({"d": record}, {"d": dict(record, ids_sha256="b")}, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Paired test ignored a change of contracts")


def check_reference():
    # Independent named coordinates from the printed Table 4, page 1004.
    cells = [
        ("heston_nn3f", "OTMP", 1.41),
        ("bs", "OTMP", 4.16),
        ("bs_nn3f", "short", 1.52),
        ("bs_nn3f", "skew_term", 0.72),
    ]
    for model, category, expected in cells:
        if benchmark("panel", model, category) != expected:
            raise AssertionError(f"Table 4 mismatch for {model}, {category}")


def main():
    check_reference()
    check_parity()
    check_metrics()
    check_inference()
    check_gradients()
    check_training()
    check_cw()
    check_heston()
    hypotheses = [dict(p=0.04), dict(p=0.005)]
    adjust(hypotheses, 4)
    np.testing.assert_allclose([r["holm_p"] for r in hypotheses], [0.12, 0.02])
    print("Synthetic checks passed.")


if __name__ == "__main__":
    main()
