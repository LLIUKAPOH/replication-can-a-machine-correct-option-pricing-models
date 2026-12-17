"""Per-date sufficient statistics for IV, price and static strike diagnostics."""

from hashlib import sha256

import numpy as np
from scipy.special import ndtr

from .data import masks


def price_from_iv(day, iv_pp):
    """BS price in index points at observed spot and discounts. No IV clipping."""
    q = day.quotes
    valid = iv_pp > 0
    price = np.full(len(day.y), np.nan)
    stock, strike, side = q.stock_pv[valid], q.strike_pv[valid], q.sign[valid]
    sd = iv_pp[valid] / 100 * np.sqrt(day.x[valid, 1])
    d1 = np.log(stock / strike) / sd + 0.5 * sd
    price[valid] = side * (stock * ndtr(side * d1) - strike * ndtr(side * (d1 - sd)))
    if not np.isfinite(price[valid]).all():
        raise ArithmeticError(f"Invalid repricing on {day.date}")
    return price


def strike_checks(day, price):
    """Adjacent distinct strikes inside each side, expiration and settlement."""
    k, q = day.strike, day.quotes
    index = np.lexsort((k, q.sign, q.term))
    strike, side, term, values = k[index], q.sign[index], q.term[index], price[index]
    step = np.diff(strike)
    same = (np.diff(term) == 0) & (np.diff(side) == 0)
    # Suppress all comparisons touching duplicated strikes. Never choose a quote by row order.
    duplicate = same & (step == 0)
    unique = ~(np.r_[False, duplicate] | np.r_[duplicate, False])
    good = np.isfinite(values) & unique
    pair = same & (step > 0) & good[1:] & good[:-1]
    slope = np.divide(np.diff(values), step, out=np.zeros_like(step), where=pair)
    triple = pair[1:] & pair[:-1]
    tol = 1e-9
    return dict(
        strike_pairs=int(pair.sum()),
        strike_triples=int(triple.sum()),
        repeated_strike_rows=int((~unique).sum()),
        monotonicity_violations=int((pair & (side[:-1] * slope > tol)).sum()),
        convexity_violations=int((triple & (np.diff(slope) < -tol)).sum()),
    )


def totals(error, forecast, mask, price_error=None, inside=None):
    selected = error[mask]
    result = dict(
        n=int(len(selected)),
        sse=float(selected @ selected),
        sae=float(np.abs(selected).sum()),
        sum_error=float(selected.sum()),
        nonpositive=int(np.count_nonzero(forecast[mask] <= 0)),
    )
    if price_error is not None:
        pe = price_error[mask & np.isfinite(price_error)]
        result.update(
            price_n=len(pe),
            price_sse=float(pe @ pe),
            price_sae=float(np.abs(pe).sum()),
            inside=int(inside[mask].sum()),
        )
    return result


def score(day, forecast, detail=False):
    if forecast.shape != day.y.shape or not np.isfinite(forecast).all() or not len(day.y):
        raise ArithmeticError(f"Invalid prediction on {day.date}")
    error = forecast - day.y
    if not np.isfinite(error).all():
        raise ArithmeticError(f"Invalid IV errors on {day.date}")
    price_error = inside = None
    q = day.quotes
    if q is not None:
        price = price_from_iv(day, forecast)
        price_error = price - (q.bid + q.ask) / 2
        inside = (price >= q.bid - 1e-9) & (price <= q.ask + 1e-9)
    record = totals(error, forecast, np.ones(len(error), dtype=bool), price_error, inside)
    if q is not None:
        record.update(strike_checks(day, price))
        record["ids_sha256"] = sha256(q.ids.astype("<i8", copy=False).tobytes()).hexdigest()
        record["target_sha256"] = sha256(day.y.astype("<f8", copy=False).tobytes()).hexdigest()
    if detail:
        record["groups"] = {
            name: totals(error, forecast, mask, price_error, inside)
            for name, mask in masks(day.x).items()
        }
    return record


def characteristics(day, forecast):
    """Store both series, including explicit missing dates, for Table 4B and Figures 3–4."""
    tags = masks(day.x)

    def series(values):
        def mean(group, term):
            subset = values[tags[group] & tags[term]]
            return float(subset.mean()) if len(subset) else np.nan

        level = mean("ATM", "short")
        skew = mean("OTMP", "short") - mean("OTMC", "short")
        values_by_name = dict(
            level=level,
            term=mean("ATM", "long") - level,
            skew=skew,
            skew_term=mean("OTMP", "long") - mean("OTMC", "long") - skew,
        )
        return {k: v if np.isfinite(v) else None for k, v in values_by_name.items()}

    observed, predicted = series(day.y), series(forecast)
    return {k: dict(observed=observed[k], predicted=predicted[k]) for k in observed}
