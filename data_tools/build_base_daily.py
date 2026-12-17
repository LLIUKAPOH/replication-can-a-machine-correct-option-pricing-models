"""Reconstruct the base daily controls from local, dated series. Never fetch revised vintages."""

import argparse
import csv
from bisect import bisect_right
from datetime import date, datetime
from math import isclose, isfinite
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "panel_spx"
FIRST_DIFF_BASE = date(2015, 12, 31)


def series(path, column, date_column="observation_date", fmt="%Y-%m-%d"):
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            stamp = datetime.strptime(row[date_column], fmt).date()
            cell = row[column].strip()
            if cell in ("", ".", "NA", "N/A"):
                continue
            if stamp in values or not isfinite(float(cell)):
                raise ValueError(f"Duplicate or invalid {column} at {stamp}")
            values[stamp] = float(cell)
    if not values:
        raise ValueError(f"No observations in {path}")
    return values


def previous(values):
    dates = sorted(values)

    def at(day):
        i = bisect_right(dates, day) - 1
        if i < 0:
            raise ValueError(f"Missing historical observation on or before {day}")
        return dates[i], values[dates[i]]

    return at


def build(source, options, out, *, rates=None):
    def fred(name):
        return series(source / f"{name}.csv", name)

    vix, epu = fred("VIXCLS"), fred("USEPUINDXD")
    ads = series(source / "ADS.csv", "ads_revised", "date")
    ltv = series(source / "LTV.csv", "CLOSE", "DATE", "%m/%d/%Y")
    rate = previous(series(rates, "DTB3") if rates else fred("DTB3"))
    components = [previous(fred(t)) for t in ("DGS10", "DGS3MO", "DBAA")]

    def spreads(day):
        observations = [get(day) for get in components]
        long, short, baa = [value for _, value in observations]
        return long - short, baa - long, any(stamp < day for stamp, _ in observations)

    with duckdb.connect() as db:
        calendar = db.execute(
            """
            select distinct date, spx_close, r, rate_carried
            from read_parquet(?) order by date
        """,
            [str(options)],
        ).fetchall()
        if len(calendar) != 878 or len({r[0] for r in calendar}) != 878:
            raise ValueError("Need one spot and rate per SPX session")
        db.execute("""
            create temp table controls (
                date date, spx_close double, r double, rate_date date, rate_carried boolean,
                vix double, epu double, ads_revised double, ltv_cboe double,
                delta_term_pp double, delta_credit_pp double, spread_inputs_carried boolean)
        """)
        prior_term, prior_credit, _ = spreads(FIRST_DIFF_BASE)
        rows = []
        for day, spot, r, carried in calendar:
            rate_day, bill = rate(day)
            if not isclose(bill / 100, r, abs_tol=1e-12) or (rate_day < day) != carried:
                raise ValueError(f"DTB3 does not match input option panel at {day}")
            term, credit, stale = spreads(day)
            # Require an exact observation for every non-yield control.
            for name, data in (("VIXCLS", vix), ("USEPUINDXD", epu), ("ADS", ads), ("LTV", ltv)):
                if day not in data:
                    raise ValueError(f"Missing observation for {name} on {day}")
            rows.append(
                (
                    day,
                    spot,
                    r,
                    rate_day,
                    carried,
                    vix[day],
                    epu[day],
                    ads[day],
                    ltv[day],
                    term - prior_term,
                    credit - prior_credit,
                    stale,
                )
            )
            prior_term, prior_credit = term, credit
        db.executemany("insert into controls values (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".pending.parquet")
        db.sql("select * from controls order by date").write_parquet(str(temp), compression="zstd")
        temp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--options", type=Path, default=PANEL / "options.parquet")
    parser.add_argument("--out", type=Path, default=PANEL / "daily.parquet")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    build(args.sources, args.options, args.out)
