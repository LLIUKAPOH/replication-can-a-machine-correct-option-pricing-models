"""Read only the local SPX tables. Trading dates define all outer splits."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ROOT / "panel_spx/options.parquet"
TENS = ROOT / "panel_spx/options_train_parity.parquet"
CONTROLS = ROOT / "panel_spx/daily_extended.parquet"
FEATURES = (
    "vix",
    "ltv_cboe",
    "tail_prob_proxy",
    "rvol_annual_proxy",
    "epu",
    "ads_revised",
    "delta_term_pp",
    "delta_credit_pp",
)
GROUPS = ("DOTMC", "OTMC", "ATM", "OTMP", "DOTMP")
CUT = "2018-01-02"
# Frozen local file counts are separate from the study design.
STRICT_COUNTS = (604749, 662445)
CALENDAR = ("2016-01-04", "2017-12-29", CUT, "2019-06-28")


@dataclass
class Quotes:
    ids: np.ndarray
    stock_pv: np.ndarray
    strike_pv: np.ndarray
    sign: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    term: np.ndarray  # exact expiry and settlement convention

    def subset(self, rows):
        return Quotes(**{k: v[rows] for k, v in vars(self).items()})


@dataclass
class Day:
    date: str
    x: np.ndarray
    y: np.ndarray
    strike: np.ndarray
    carry: np.ndarray
    quotes: Quotes | None = None

    def subset(self, rows):
        quotes = None if self.quotes is None else self.quotes.subset(rows)
        return Day(
            self.date, self.x[rows], self.y[rows], self.strike[rows], self.carry[rows], quotes
        )


def check_snapshot(days, inclusive):
    sizes = (
        sum(len(d.y) for d in days if d.date < CUT),
        sum(len(d.y) for d in days if d.date >= CUT),
    )
    if inclusive:
        if sum(sizes) != 1271354:
            raise ValueError("Review the inclusive local input snapshot")
    elif sizes != STRICT_COUNTS:
        raise ValueError("Review the strict local input snapshot")


def read_days(inclusive, parity="standard", options=OPTIONS):
    """Share only evaluation keys across parity arms. Training never uses the other arm."""
    op = ">=" if inclusive else ">"
    if parity not in ("standard", "tens", "common-standard", "common-tens"):
        raise ValueError("Unknown parity design")
    tens = parity in ("tens", "common-tens")
    current, other = (TENS, options) if tens else (options, TENS)
    paths = [str(current)]
    join, common = "", ""
    if parity.startswith("common-"):
        # Restrict the scored rows only. Using the intersection for training would
        # let a rejected standard-arm quote influence the 'tens' training set.
        join = f"""
          left join (select date, optionid, strike, exdate, cp_flag, am_settlement,
                            bid, ask, spx_close, r, 1 as matched
                     from read_parquet(?) where mid {op} 0.125) b
          using(date,optionid,strike,exdate,cp_flag,am_settlement,bid,ask,spx_close,r)
        """
        paths.append(str(other))
        common = "and (a.strike%10=0 or b.matched=1)"
    with duckdb.connect() as db:
        if parity != "standard":
            if db.execute(
                """
                select count(*) from read_parquet(?) where parity_strike is null or parity_strike%10<>0
            """,
                [str(TENS)],
            ).fetchone()[0]:
                raise ValueError("The training-parity input must use K divisible by ten throughout")
        a = db.execute(
            f"""
            select a.date, a.optionid, a.moneyness, a.tau, a.strike, 100*a.iv as y,
                   a.r-a.q as carry, a.spx_close*exp(-a.q*a.tau) as stock_pv,
                   a.strike*exp(-a.r*a.tau) as strike_pv, a.bid, a.ask,
                   case a.cp_flag when 'C' then 1 when 'P' then -1 end as side,
                   2*(a.exdate::date-date '1970-01-01')+a.am_settlement::integer as term_id
            from read_parquet(?) a {join}
            where a.mid {op} 0.125 {common} order by a.date,a.optionid
        """,
            paths,
        ).fetchnumpy()
    if any(np.ma.is_masked(col) for col in a.values()):
        raise ValueError("Missing required option input")
    dates, starts = np.unique(a["date"], return_index=True)
    y = a["y"]
    if len(dates) != 878:
        raise ValueError("Require the 878-session study calendar")
    if not all(np.isfinite(a[k]).all() for k in a if k != "date") or np.min(y) <= 0:
        raise ValueError("Invalid inputs")
    if (
        np.any(a["bid"] < 0)
        or np.any(a["ask"] < a["bid"])
        or np.any(a["stock_pv"] <= 0)
        or np.any(a["strike_pv"] <= 0)
    ):
        raise ValueError("Invalid quote or present value")
    days = []
    for day, i, j in zip(dates, starts, [*starts[1:], len(y)]):
        s = slice(i, j)
        x = np.column_stack([a["moneyness"][s], a["tau"][s]])
        if (np.diff(a["optionid"][s]) <= 0).any() or (x <= 0).any():
            raise ValueError(f"Invalid day {day}")
        quotes = Quotes(
            *(
                a[k][s]
                for k in ("optionid", "stock_pv", "strike_pv", "side", "bid", "ask", "term_id")
            )
        )
        days.append(Day(str(day)[:10], x, y[s], a["strike"][s], a["carry"][s], quotes))
    if tuple(days[i].date for i in [0, 502, 503, -1]) != CALENDAR:
        raise ValueError("Unexpected trading calendar")
    if parity == "standard" and options.resolve() == OPTIONS.resolve():
        check_snapshot(days, inclusive)
    return days


def read_controls(days, path=CONTROLS):
    with duckdb.connect() as db:
        rows = db.execute(
            f"""
          select date, spx_close, r, {",".join(FEATURES)}, spot_variance_proxy,
                 uses_spy or uses_atm or tail_method='nearest' as flagged
          from read_parquet(?) order by date
        """,
            [str(path)],
        ).fetchall()
    if [str(r[0]) for r in rows] != [d.date for d in days]:
        raise ValueError("Control dates must exactly match the full quote calendar")
    for d, row in zip(days, rows, strict=True):
        spot, r = row[1:3]
        if not np.allclose(d.x[:, 0] * d.strike, spot, rtol=1e-10, atol=1e-10) or not np.allclose(
            d.quotes.strike_pv, d.strike * np.exp(-r * d.x[:, 1]), rtol=1e-10, atol=1e-10
        ):
            raise ValueError(f"SPX or rate disagrees with the option inputs at {d.date}")
    values = np.array([r[3:-1] for r in rows], dtype=float)
    if (
        not np.isfinite(values).all()
        or (values[:, -1] <= 0).any()
        or any(r[-1] is None for r in rows)
    ):
        raise ValueError("Incomplete controls or invalid spot variance")
    return values[:, :-1], values[:, -1], np.array([r[-1] for r in rows], dtype=bool)


def masks(x):
    buckets = np.searchsorted([0.90, 0.97, 1.03, 1.10], x[:, 0], side="right")
    short = np.rint(x[:, 1] * 365) <= 60
    return {**{name: buckets == j for j, name in enumerate(GROUPS)}, "short": short, "long": ~short}
