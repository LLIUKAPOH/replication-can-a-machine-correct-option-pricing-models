"""Construct same-day neighbours without exposing hidden quote fields."""

from dataclasses import dataclass

import duckdb
import numpy as np

from replication.data import TENS

FEATURES = (
    "moneyness",
    "log_tau",
    "log_gap_over_spot",
    "asymmetry",
    "log_volume",
    "log_relative_spread",
    "log_disagreement",
)


@dataclass(frozen=True)
class Query:
    date: str
    x: np.ndarray
    strike: np.ndarray
    side: np.ndarray
    term: np.ndarray

    @classmethod
    def from_day(cls, day):
        return cls(day.date, day.x, day.strike, day.quotes.sign, day.quotes.term)


@dataclass(frozen=True)
class Design:
    # All arrays except x are indexed by the entire query. x contains pairs only.
    covered: np.ndarray
    nn: np.ndarray
    local: np.ndarray
    gap: np.ndarray
    x: np.ndarray

    def mixture(self, w):
        # Without a left/right bracket, both specialists return the NN.
        w = np.asarray(w)
        if (
            w.shape not in [(), (int(self.covered.sum()),)]
            or not np.isfinite(w).all()
            or np.any((w < 0) | (w > 1))
        ):
            raise ValueError("Invalid mixing weights")
        out = self.nn.copy()
        use = self.covered
        out[use] = self.local[use] + w * (self.nn[use] - self.local[use])
        return out


def visible_volumes(days):
    with duckdb.connect(config={"threads": 2}) as db:
        table = db.execute(
            """
            select date, optionid, volume from read_parquet(?)
            where mid > 0.125 and strike % 10 = 0 order by date, optionid
        """,
            [str(TENS)],
        ).fetchnumpy()
    dates, starts = np.unique(table["date"], return_index=True)
    if len(dates) != len(days) or np.any(table["volume"] <= 0):
        raise ValueError("Invalid volume table")
    out = {}
    for day, date, a, b in zip(
        days, dates, starts, [*starts[1:], len(table["volume"])], strict=True
    ):
        ids = day.quotes.ids[day.strike % 10 == 0]
        if day.date != str(date)[:10] or not np.array_equal(ids, table["optionid"][a:b]):
            raise ValueError(f"Volume keys do not match on {day.date}")
        out[day.date] = table["volume"][a:b].astype(float)
    return out


def neighbours(visible, query):
    """Search in (expiration incl. AM/PM, side, strike) order."""
    if (
        visible.date != query.date
        or np.any(visible.strike % 10 != 0)
        or np.any(query.strike % 10 == 0)
        or not len(visible.strike)
    ):
        raise ValueError("Inconsistent date or strike mask")
    q = visible.quotes

    def key(term, side, k):
        return np.rec.fromarrays([term, side, k], names="term,side,strike")

    known = key(q.term, q.sign, visible.strike)
    idx = np.argsort(known)
    keys = known[idx]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("Ambiguous visible strike")
    pos = np.searchsorted(keys, key(query.term, query.side, query.strike))
    left = idx[np.maximum(pos - 1, 0)]
    right = idx[np.minimum(pos, len(idx) - 1)]
    use = (pos > 0) & (pos < len(idx))
    for j in (left, right):
        use &= (q.term[j] == query.term) & (q.sign[j] == query.side)
    return use, left[use], right[use]


def design(visible, volume, query, nn):
    q = visible.quotes
    if (
        volume.shape != visible.strike.shape
        or np.any(volume <= 0)
        or nn.shape != query.strike.shape
        or not np.isfinite(nn).all()
    ):
        raise ValueError("Inconsistent design inputs")
    use, left, right = neighbours(visible, query)
    a, b = visible.strike[left], visible.strike[right]
    gap = b - a
    frac = (query.strike[use] - a) / gap
    if np.any((frac <= 0) | (frac >= 1)):
        raise ArithmeticError("Local extrapolation is forbidden")
    local = nn.astype(float, copy=True)
    local[use] = visible.y[left] + frac * (visible.y[right] - visible.y[left])
    spread = 2 * (q.ask - q.bid) / (q.ask + q.bid)
    avg_spread = (spread[left] + spread[right]) / 2
    avg_log_vol = (np.log1p(volume[left]) + np.log1p(volume[right])) / 2
    m, tau = query.x[use].T
    spot = query.strike[use] * m
    x = np.column_stack(
        (
            m,
            np.log(tau),
            np.log(gap / spot),
            np.abs(2 * frac - 1),
            avg_log_vol,
            np.log(np.maximum(avg_spread, 1e-8)),
            np.log1p(np.abs(nn[use] - local[use])),
        )
    )
    if not np.isfinite(x).all() or not np.isfinite(local).all():
        raise ArithmeticError("Non-finite interpolation design")
    full_gap = np.zeros(len(use))
    full_gap[use] = gap
    return Design(use, nn.astype(float, copy=False), local, full_gap, x)
