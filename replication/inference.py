"""Paired quote-weighted losses with dependence across trading days."""

from functools import lru_cache
from math import sqrt

import numpy as np
from scipy.stats import norm

from .data import CONTROLS, OPTIONS
from .heston import DEFAULT_NODES, DEFAULT_WIDTH

PRIMARY = {
    "surface": [
        ("H1", "ahbs", "ahbs_nn3"),
        ("H2", "bs_nn3", "ahbs_nn3"),
        ("H3a", "ahbs_nn1", "ahbs_nn3"),
        ("H3b", "ahbs_nn5", "ahbs_nn3"),
    ],
    "panel": [("H4_BS", "bs_nn3", "bs_nn3f"), ("H4_Heston", "heston_nn3", "heston_nn3f")],
}
BOOT_REPS = 1999
BOOT_MEAN = 10
BOOT_SEED = 2026


def paired_test(a, b, n, lag):
    """Ratio estimator of pooled MSE difference with Bartlett HAC uncertainty."""
    diff = a - b
    estimate = diff.sum() / n.sum()
    influence = (diff - n * estimate) / n.mean()
    t = len(influence)
    if lag < 0 or lag >= t:
        raise ValueError("Need more testing dates than HAC lags")
    long_variance = influence @ influence / t
    for j in range(1, lag + 1):
        covariance = influence[j:] @ influence[:-j] / t
        long_variance += 2 * (1 - j / (lag + 1)) * covariance
    se = np.sqrt(long_variance / t)
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Degenerate loss-difference series")
    z = estimate / se
    return dict(
        lag=lag,
        delta_mse=estimate,
        se=se,
        z=z,
        p=2 * norm.sf(abs(z)),
        ci95=[estimate - 1.96 * se, estimate + 1.96 * se],
        days_b_better=int(np.sum(diff > 0)),
    )


def default_design(cfg):
    """Estimation choices fixed before these new fits, following earlier related runs."""
    common = (
        not cfg.inclusive
        and cfg.seed == 42
        and cfg.profile == "archive"
        and cfg.scale == "zscore"
        and cfg.steps == 1000
        and not cfg.pilot
        and cfg.options.resolve() == OPTIONS.resolve()
    )
    if cfg.stage == "surface":
        return common and not cfg.inner and not cfg.inner_control and cfg.parity == "standard"
    return (
        common
        and cfg.controls.resolve() == CONTROLS.resolve()
        and cfg.timing == "current"
        and cfg.nodes == DEFAULT_NODES
        and cfg.width_scale == DEFAULT_WIDTH
        and cfg.heston_start == "default"
        and cfg.max_nfev == 100
    )


def adjust(items, total):
    """Holm step-down. Unobserved tests contribute p=1 to the family."""
    if len(items) > total or any(not 0 <= r["p"] <= 1 for r in items):
        raise ValueError("Invalid family or p-values")
    running = 0.0
    for i, row in enumerate(sorted(items, key=lambda x: x["p"])):
        running = min(1.0, max(running, (total - i) * row["p"]))
        row["holm_p"] = running
        row["reject_5pct"] = running <= 0.05


def paired_arrays(left, right, expected):
    dates = sorted(left)
    if len(dates) != expected or dates != sorted(right):
        raise ValueError("Paired tests require the complete common evaluation calendar")
    for d in dates:
        keys = ("n", "ids_sha256", "target_sha256", "origin", "control_date")
        if any(left[d][k] != right[d][k] for k in keys):
            raise ValueError(f"Unequal contracts, targets or origin at {d}")

    def values(part, key):
        return np.array([part[d][key] for d in dates], dtype=float)

    n = values(left, "n")
    x, y = values(left, "sse"), values(right, "sse")
    u, v = values(left, "sae"), values(right, "sae")
    if (n <= 0).any() or not all(np.all(np.isfinite(a) & (a >= 0)) for a in (n, x, y, u, v)):
        raise ValueError("Invalid losses or observation counts")
    return dates, n, x, y, u, v


@lru_cache(maxsize=2)
def stationary_indices(t, repetitions=BOOT_REPS, mean_length=BOOT_MEAN, seed=BOOT_SEED):
    """Stationary bootstrap. Each column continues a circular block or restarts it."""
    rng = np.random.default_rng(seed)
    idx = np.empty((repetitions, t), dtype=np.int32)
    idx[:, 0] = rng.integers(t, size=repetitions)
    for j in range(1, t):
        starts = rng.random(repetitions) < 1.0 / mean_length
        idx[:, j] = np.where(starts, rng.integers(t, size=repetitions), (idx[:, j - 1] + 1) % t)
    idx.flags.writeable = False
    return idx


def bootstrap(n, x, y, u, v):
    """Pointwise percentile intervals. Resample the same dates for both models and counts."""
    idx = stationary_indices(len(n))
    size = n[idx].sum(axis=1)
    a, b = x[idx].sum(axis=1) / size, y[idx].sum(axis=1) / size
    intervals = dict(
        bootstrap_repetitions=BOOT_REPS, mean_block_days=BOOT_MEAN, bootstrap_seed=BOOT_SEED
    )
    for metric, sample in [
        ("mse_pp2", a - b),
        ("rmse_pp", np.sqrt(a) - np.sqrt(b)),
        ("mae_pp", (u - v)[idx].sum(axis=1) / size),
    ]:
        lo, hi = np.quantile(sample, [0.025, 0.975])
        intervals[f"boot_{metric}_lo"] = float(lo)
        intervals[f"boot_{metric}_hi"] = float(hi)
    return intervals


def diagnostics(dates, origins, n, x, y, u, v):
    """Sensitivity only. Ex-post deletions never supply a primary p-value."""
    diff = x - y
    delta = diff.sum() / n.sum()
    influence = (diff - n * delta) / n.mean()
    ss = influence @ influence
    result = {
        f"influence_acf_{lag}": float(influence[lag:] @ influence[:-lag] / ss) if ss else None
        for lag in (1, 5, 10, 21)
    }
    largest = np.argsort(-np.abs(influence), kind="stable")[:2]
    keep = np.ones(len(dates), dtype=bool)
    keep[largest] = False
    stress = "2018-02-05"
    normal = np.array([stress not in (date, origin) for date, origin in zip(dates, origins)])
    result.update(
        mean_daily_delta_mse_pp2=float((diff / n).mean()),
        median_daily_delta_mse_pp2=float(np.median(diff / n)),
        q10_daily_delta_mse_pp2=float(np.quantile(diff / n, 0.1)),
        q90_daily_delta_mse_pp2=float(np.quantile(diff / n, 0.9)),
        largest_abs_influence_1=dates[largest[0]],
        largest_abs_influence_2=dates[largest[1]],
        gain_share_top2=float(diff[largest].sum() / diff.sum()) if diff.sum() else None,
        delta_mse_ex_top2_pp2=float(diff[keep].sum() / n[keep].sum()),
        stress_dropped_days=int((~normal).sum()),
        delta_mse_ex_stress_pp2=float(diff[normal].sum() / n[normal].sum()),
        **bootstrap(n, x, y, u, v),
    )
    return result


def comparison(n, x, y, u, v):
    ra, rb = sqrt(x.sum() / n.sum()), sqrt(y.sum() / n.sum())
    return dict(
        days=len(n),
        n=int(n.sum()),
        baseline_ivrmse_pp=ra,
        alternative_ivrmse_pp=rb,
        delta_ivrmse_pp=ra - rb,
        delta_ivmae_pp=float((u - v).sum() / n.sum()),
        reduction_pct_of_baseline=100 * (1 - rb / ra) if ra else None,
        gain_pct_of_alternative=100 * (ra / rb - 1) if rb else None,
        win_share_b=float((x > y).mean()),
        days_tied=int(np.sum(x == y)),
    )


def inference(cfg, observations):
    specs = PRIMARY[cfg.stage]
    expected = 877 if cfg.stage == "surface" else 375
    planned = default_design(cfg)
    tests, sensitivity = [], []
    for hypothesis, a, b in specs:
        if a not in observations or b not in observations:
            continue
        left, right = observations[a], observations[b]
        dates, n, x, y, u, v = paired_arrays(left, right, expected)
        pair = dict(
            hypothesis=hypothesis,
            baseline=a,
            alternative=b,
            family=cfg.stage,
            family_size=len(specs),
            **comparison(n, x, y, u, v),
        )
        origins = [left[d]["origin"] for d in dates]
        sensitivity.append(dict(**pair, **diagnostics(dates, origins, n, x, y, u, v)))
        for lag in (5, 10, 21):
            try:
                result = paired_test(x, y, n, lag)
            except ValueError as exc:
                if "Degenerate" not in str(exc):
                    raise
                result = dict(
                    lag=lag,
                    delta_mse=float((x - y).sum() / n.sum()),
                    se=None,
                    z=None,
                    p=None,
                    ci95=[None, None],
                    days_b_better=int(np.sum(x > y)),
                )
            lo, hi = result.pop("ci95")
            row = dict(
                **pair,
                primary=bool(planned and lag == 5),
                ci_lo_pp2=lo,
                ci_hi_pp2=hi,
                holm_p=None,
                reject_5pct=None,
                **result,
            )
            tests.append(row)
    for lag in (5, 10, 21):
        batch = [t for t in tests if t["lag"] == lag]
        estimable = [t for t in batch if t["p"] is not None]
        adjust(estimable, len(specs))
        for row in batch:
            row["family_complete"] = len(estimable) == len(specs)
            row["status"] = "ok" if row["p"] is not None else "degenerate_hac"
            delta = row["delta_mse"]
            row["direction"] = "alternative" if delta > 0 else "baseline" if delta < 0 else "tie"
            row["alternative_better_5pct"] = bool(row["reject_5pct"] and delta > 0)
    return tests, sensitivity
