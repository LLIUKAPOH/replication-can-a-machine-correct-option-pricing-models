"""Rebuild the 2016–2019 SPX option panel from the three original downloads."""

import argparse
import gzip
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
from scipy.special import ndtr


def select_period(archive, target):
    # The source spans 2000–2025. Stream it once and stage only the study dates.
    with gzip.open(archive, "rb") as src, target.open("wb") as out:
        header = next(src).removeprefix(b"\xef\xbb\xbf")
        if not header.startswith(b"secid,date,"):
            raise ValueError("Expected WRDS CSV beginning with secid,date in ISO format")
        out.write(header)
        for row in src:
            if row.startswith(b"108105,") and b"2016-01-04" <= row[7:17] <= b"2019-06-28":
                out.write(row)


def implied_volatility(a):
    stock, strike, mid = a["stock_pv"], a["strike_pv"], a["mid"]
    root_t = np.sqrt(a["tau"])
    log_ratio = np.log(stock / strike)
    sign = np.where(a["is_call"], 1.0, -1.0)

    def price(vol):
        sd = vol * root_t
        d1 = log_ratio / sd + 0.5 * sd
        return sign * (stock * ndtr(sign * d1) - strike * ndtr(sign * (d1 - sd)))

    low, high = np.zeros(len(mid)), np.ones(len(mid))
    while (price(high) < mid).any():
        high *= 2
        if high[0] > 64:
            raise ValueError("Failed to bracket implied volatility")
    for _ in range(42):
        center = (low + high) / 2
        below = price(center) < mid
        low = np.where(below, center, low)
        high = np.where(below, high, center)
    iv = (low + high) / 2
    if not np.all(np.abs(price(iv) - mid) < 1e-7):
        raise ValueError("IV repricing failed")
    return iv


def create_pairs(con, tens_only=False):
    """Derive discounted spot from matched legs before applying any OTM filter."""
    allowed = "where strike % 10 = 0" if tens_only else ""
    con.execute(f"""
        create temp table pairs as
        with prices as (
          select date,exdate,am_settlement,strike,spx_close,r,tau,
                 max(mid) filter(cp_flag='C') as c, max(mid) filter(cp_flag='P') as p
          from quotes {allowed} group by all
        )
        select date,exdate,am_settlement,strike as parity_strike,
               c-p+strike*exp(-r*tau) as stock_pv, c as parity_call, p as parity_put
        from prices where stock_pv>0
        qualify row_number() over (
            partition by date,exdate,am_settlement order by abs(strike-spx_close),strike
        )=1
    """)


def pair_coverage(con, fallback):
    """Measure losses before the pricing bounds. A term is date, expiry, settlement."""
    con.execute("""
        create temp table candidates as
        select * from quotes
        where volume>0 and mid>=0.125 and strike%5=0 and moneyness between 0.8 and 1.6
          and ((cp_flag='C' and strike>=spx_close) or (cp_flag='P' and strike<spx_close))
    """)
    if fallback:
        # Accept an externally normalized annual continuously compounded decimal q.
        con.execute(
            """
            create temp table external_q as
            select date::date as date, q::double as q from read_csv_auto(?)
        """,
            [str(fallback)],
        )
        if not con.execute("""
            select count(*)>0 and count(*)=count(distinct date)
               and count(*)=count(q) and bool_and(isfinite(q))
            from external_q
        """).fetchone()[0]:
            raise ValueError("Expected exactly one finite external yield per supplied date")
        con.execute("""
            insert into pairs
            select distinct c.date, c.exdate, c.am_settlement, null,
                            c.spx_close*exp(-e.q*c.tau), null, null
            from candidates c join external_q e using(date)
            anti join pairs p using(date,exdate,am_settlement)
        """)
    summary = {}
    for name, op in [("inclusive", ">="), ("strict", ">")]:
        result = con.execute(f"""
            with terms as (
              select date,exdate,am_settlement,parity_strike,stock_pv,count(*) as n
              from candidates left join pairs using(date,exdate,am_settlement)
              where mid {op} 0.125 group by all
            )
            select count(*) as terms, sum(n) as candidates,
                   countif(parity_strike is null) as terms_without_pair,
                   sum(if(parity_strike is null,n,0)) as quotes_without_pair,
                   countif(parity_strike is null and stock_pv is not null) as terms_using_fallback,
                   countif(stock_pv is null) as missing_terms_dropped,
                   sum(if(stock_pv is null,n,0)) as missing_quotes_dropped
            from terms
        """)
        names = [col[0] for col in result.description]
        summary[name] = dict(zip(names, result.fetchone()))
    return summary


def held_legs(con):
    """Cross-check the exact mid used in the selected pair against the scored OTM leg."""
    result = {}
    for name, op in [("strict", ">"), ("inclusive", ">=")]:
        record = con.execute(f"""
            with terms as (
                select date,exdate,am_settlement,countif(s.strike%10=0) as train_n,
                       countif(s.strike%10<>0 and s.strike=p.parity_strike
                             and s.mid=if(s.cp_flag='C',p.parity_call,p.parity_put))>0 as hit
                from selected s join pairs p using(date,exdate,am_settlement)
                where s.mid {op} 0.125 group by date,exdate,am_settlement
            )
            select count(*) as terms,countif(hit) as terms_matching_test_mid,
                   sum(train_n) as train_quotes,
                   sum(if(hit,train_n,0)) as train_quotes_using_test_mid from terms
        """)
        names = [col[0] for col in record.description]
        result[name] = dict(zip(names, record.fetchone()))
    return result


def assemble(args, tmp, *, study=None):
    data = study if study is not None else tmp / "study.csv"
    if study is None:
        select_period(args.quotes, data)
    con = duckdb.connect(str(tmp / "build.db"))
    con.execute("set threads=2")
    con.execute("set memory_limit='1500MB'")
    con.execute(
        """
        create table daily as
        with spots as (
          select date, close::double as spx_close
          from read_csv_auto(?, compression='gzip')
          where secid=108105 and date between '2016-01-04' and '2019-06-28'
        ), rates as (
          select observation_date as rate_date, DTB3::double/100 as r
          from read_csv_auto(?, nullstr=['','.','NA','N/A']) where DTB3 is not null
        )
        select date, spx_close, r, rate_date<date as rate_carried
        from spots asof left join rates on date>=rate_date
    """,
        [str(args.index), str(args.rates)],
    )
    if con.execute(
        "select count(*),count(distinct date),count(r),sum(rate_carried) from daily"
    ).fetchone() != (878, 878, 878, 5):
        raise ValueError("Unexpected dates in SPX or DTB3 input")
    con.execute(
        """
        create table quotes as
        with typed as (
          select date::date as date, optionid::bigint as optionid, exdate::date as exdate,
                 cp_flag, am_settlement::int as am_settlement, strike_price::int/1000.0 as strike,
                 best_bid::double as bid, best_offer::double as ask, volume::int as volume,
                 impl_volatility::double as iv_wrds
          from read_csv(?, header=true, all_varchar=true, parallel=false,
                        nullstr=['','.','NA','N/A'], buffer_size=1048576)
          where exercise_style='E'
        )
        select *, (bid+ask)/2 as mid, exdate-date-am_settlement as dte,
               dte/365.0 as tau, spx_close/strike as moneyness
        from typed join daily using(date)
        where dte between 20 and 240 and ask>=bid and bid>=0
    """,
        [str(data)],
    )
    create_pairs(con, args.parity_tens)
    coverage = pair_coverage(con, args.fallback_q)
    coverage.update(tens_only=args.parity_tens, external_q_supplied=bool(args.fallback_q))
    print("Pre-bound parity coverage", coverage)
    con.execute("""
        create table selected as
        select row_number() over(order by date,optionid) as idx, date,optionid,exdate,cp_flag,
               am_settlement,strike,bid,ask,mid,volume,spx_close,r,rate_carried,dte,tau,moneyness,
               parity_strike,-ln(stock_pv/spx_close)/tau as q,iv_wrds,stock_pv,
               strike*exp(-r*tau) as strike_pv
        from candidates join pairs using(date,exdate,am_settlement)
        where (cp_flag='C' and mid>greatest(0,stock_pv-strike_pv) and mid<stock_pv)
           or (cp_flag='P' and mid>greatest(0,strike_pv-stock_pv) and mid<strike_pv)
    """)
    coverage["post_bounds"] = held_legs(con)
    if args.parity_tens and any(
        r["terms_matching_test_mid"] for r in coverage["post_bounds"].values()
    ):
        raise ValueError("Held-out parity leg leaked into the training-parity build")
    inputs = con.execute("""
        select idx,stock_pv,strike_pv,mid,tau,cp_flag='C' as is_call from selected order by idx
    """).fetchnumpy()
    if len(inputs["idx"]) == 0:
        raise ValueError("No eligible SPX quotes")
    con.register("implied", {"idx": inputs["idx"], "iv": implied_volatility(inputs)})
    con.sql("""
        select * exclude(idx,stock_pv,strike_pv)
        from selected join implied using(idx) order by date,optionid
    """).write_parquet(str(args.out), compression="zstd")
    args.out.with_suffix(".parity.json").write_text(
        json.dumps(coverage, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved", len(inputs["idx"]), "option-days to", args.out)
    con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("quotes", "index", "rates", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--parity-tens",
        action="store_true",
        help="Use only K divisible by ten for both legs of parity",
    )
    parser.add_argument("--fallback-q", type=Path, help="Optional CSV date,q (continuous decimal)")
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".parity.json").exists():
        parser.error("Choose a new output file to preserve the existing panel")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        assemble(args, Path(tmp_dir))
