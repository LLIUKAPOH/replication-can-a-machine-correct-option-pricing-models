"""Build optional daily controls without changing the original option panel."""

import argparse
import csv
import io
import math
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path

import duckdb

if __package__:
    from .short_quotes import extract
else:
    from short_quotes import extract


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "panel_spx"


def oxford_variance(con, archive, tmp):
    """Read the public rumidas R data with base R when no prepared subset exists."""
    subset = PANEL / "rv5_oxford.parquet"
    if subset.exists():
        con.read_parquet(str(subset)).create_view("ox")
        return
    target = tmp / "oxford.csv"
    script = """
    args <- commandArgs(trailingOnly=TRUE)
    load(args[1])
    stopifnot(exists("rv5"), ncol(rv5)==1L)
    stamp <- as.POSIXct(as.numeric(attr(rv5, "index")),origin="1970-01-01",tz="GMT")
    x <- data.frame(date=as.Date(stamp,tz="GMT"),rv5_oxford=as.numeric(rv5))
    write.csv(x, args[2], row.names=FALSE)
    """
    subprocess.run(["Rscript", "--vanilla", "-e", script, str(archive), str(target)], check=True)
    con.execute(
        """
        create temp table ox as
        select date, rv5_oxford, sqrt(rv5_oxford) as rvol_daily,
               sqrt(252*rv5_oxford) as rvol_annual
        from days left join read_csv_auto(?) using(date)
        order by date
    """,
        [str(target)],
    )
    if con.execute("select count(*), count(rv5_oxford) from ox").fetchall()[0] != (878, 876):
        raise ValueError("Unexpected dates in the Oxford-Man sample")
    pending = subset.with_suffix(".pending.parquet")
    con.table("ox").write_parquet(str(pending), compression="zstd")
    pending.replace(subset)


def spy_variances(archive, output):
    """Use open and 5-minute closes. Validate repeated bars before deduplication."""
    bars = defaultdict(dict)
    with zipfile.ZipFile(archive) as source:
        with source.open("1_min_SPY_2008-2021.csv") as raw:
            records = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
            next(records)
            for row in records:
                stamp = row[1]
                if not "20160104" <= stamp[:8] <= "20190628":
                    continue
                day, time = stamp.split()
                hour, minute, _ = map(int, time.split(":"))
                offset = 60 * hour + minute - 450  # Source starts the session at 07:30.
                value = float(row[2]), float(row[5])
                if bars[day].setdefault(offset, value) != value:
                    raise ValueError(f"Conflicting duplicate SPY bar {stamp}")

    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "rv5_spy", "spy_intervals"])
        for day, quotes in sorted(bars.items()):
            n = len(quotes)
            if n not in (210, 390) or set(quotes) != set(range(n)):
                raise ValueError(f"Unexpected SPY session {day}")
            prices = [quotes[0][0]] + [quotes[j][1] for j in range(4, n, 5)]
            variance = sum(math.log(b / a) ** 2 for a, b in zip(prices, prices[1:]))
            writer.writerow([date.fromisoformat(day), variance, n // 5])


def prepare_quotes(con, quotes):
    con.execute(
        """
        create temp table short as
        select q.*, (bid+ask)/2 as mid, strike/spx_close as relative_k, d.r
        from read_csv_auto(?) q join days d using(date)
        where bid > 0 and ask between bid and 10*bid
    """,
        [str(quotes)],
    )
    # dP/dK = exp(-rT) Q(S_T <= K). Estimate it across nearby strikes,
    # never across different expirations or settlement conventions.
    con.execute("""
        create temp table tail as
        with slopes as (
          select date, dte, exdate, am, count(*) as n,
                 exp(max(r)*dte/365.0)*regr_slope(mid, strike) as probability
          from short
          where side='P' and abs(relative_k-0.90) < 0.015
          group by date, dte, exdate, am
          having n >= 4 and min(relative_k)<0.90 and max(relative_k)>0.90
             and min(mid)<max(mid) and probability>0 and probability<=1
        ), by_term as (
          select * from slopes
          qualify row_number() over(partition by date,dte order by n desc, am, exdate)=1
        ), brackets as (
          select date, max(dte) filter(dte<=7) as lower_dte,
                 min(dte) filter(dte>=7) as upper_dte
          from by_term group by date
        )
        select b.date, lower_dte, upper_dte,
               case when lower_dte=upper_dte then 'exact'
                    when lower_dte is null or upper_dte is null then 'nearest'
                    else 'interpolated' end as tail_method,
               case when lower_dte<upper_dte then
                 ((upper_dte-7)*l.probability+(7-lower_dte)*u.probability)/(upper_dte-lower_dte)
                 else coalesce(l.probability,u.probability) end as tail_prob_proxy
        from brackets b
        left join by_term l on l.date=b.date and l.dte=b.lower_dte
        left join by_term u on u.date=b.date and u.dte=b.upper_dte
    """)
    con.execute("""
        create temp table atm as
        select date,dte as atm_dte,median(iv) as atm_iv_near_week
        from short where abs(relative_k-1)<0.01 and iv>0
        group by date,dte,am
        qualify row_number() over(partition by date order by abs(dte-7), dte, am)=1
    """)


def build(source, quotes, tmp, base, output):
    con = duckdb.connect()
    con.execute("set threads=3")
    con.execute("set memory_limit='1500MB'")
    con.read_parquet(str(base)).create_view("days")
    oxford_variance(con, source / "rv5.rda", tmp)
    if (source / "LTV.csv").exists():
        mismatch = con.execute(
            """
            select count(*), countif(ltv_cboe is distinct from close)
            from days left join read_csv_auto(?, dateformat='%m/%d/%Y') using(date)
        """,
            [str(source / "LTV.csv")],
        ).fetchall()[0]
        if mismatch != (878, 0):
            raise ValueError(f"Daily LTV mismatch: {mismatch}")
    con.execute(
        """
        create temp table spot as
        select date, close as spotvol_cboe
        from read_csv_auto(?, dateformat='%m/%d/%Y', nullstr=['','.','NA','N/A'])
    """,
        [str(source / "SPOTVOL.csv")],
    )
    spy_file = tmp / "spy_variance.csv"
    spy_variances(source / "spy.zip", spy_file)
    con.read_csv(str(spy_file)).create_view("spy")
    prepare_quotes(con, quotes)
    con.execute("""
        create temp table ready as
        select days.*, rv5_oxford, rv5_spy, spy_intervals,
               rv5_oxford is null as uses_spy,
               sqrt(252 * coalesce(rv5_oxford,rv5_spy)) as rvol_annual_proxy,
               spotvol_cboe, atm_dte, atm_iv_near_week,
               spotvol_cboe is null as uses_atm,
               coalesce(spotvol_cboe/100, atm_iv_near_week)^2 as spot_variance_proxy,
               tail_prob_proxy, tail_method, lower_dte, upper_dte
        from days left join ox using(date) left join spy using(date)
        left join spot using(date) left join atm using(date) left join tail using(date)
        order by date
    """)
    checks = con.execute("""
        select count(*), count(distinct date),
               countif(rvol_annual_proxy>0 and spot_variance_proxy>0
                       and tail_prob_proxy between 0 and 1),
               countif(uses_spy), countif(uses_atm) from ready
    """).fetchone()
    if checks[:3] != (878, 878, 878):
        raise ValueError(f"Daily coverage check failed: {checks}")
    print("Rows, unique dates, complete dates, SPY, ATM:", checks)
    print(con.execute("select tail_method,count(*) from ready group by 1").fetchall())
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending.parquet")
    con.table("ready").write_parquet(str(pending), compression="zstd")
    saved = con.execute("select count(*) from read_parquet(?)", [str(pending)]).fetchone()[0]
    if saved != checks[0]:
        raise ValueError("Saved file is incomplete")
    pending.replace(output)
    con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, help="Directory with SPOTVOL.csv and spy.zip")
    parser.add_argument("--base", type=Path, default=PANEL / "daily.parquet")
    parser.add_argument("--out", type=Path, default=PANEL / "daily_extended.parquet")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--wrds", type=Path, help="Original WRDS option chain, CSV.gz")
    inputs.add_argument("--short", type=Path, help="CSV made by short_quotes.py")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path to preserve the existing panel")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        quotes = args.short or tmp / "short.csv"
        if args.wrds:
            extract(args.wrds, quotes)
        build(args.sources, quotes, tmp, args.base, args.out)
