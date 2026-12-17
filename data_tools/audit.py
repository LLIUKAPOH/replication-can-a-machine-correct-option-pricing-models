"""Reconcile Table 1 and verify contract continuity. Daily controls are optional."""

import csv
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = [
    ("DOTMC", 8813, 14691),
    ("OTMC", 135224, 70079),
    ("ATM", 250283, 81325),
    ("OTMP", 222245, 77681),
    ("DOTMP", 239514, 167336),
]
PAPER_IV = [
    (16.72, 3.44),
    (12.44, 2.43),
    (11.17, 3.41),
    (10.92, 2.72),
    (11.65, 4.08),
    (13.13, 3.32),
    (17.50, 4.00),
    (17.13, 3.11),
    (29.28, 8.31),
    (25.87, 5.45),
]


def check_matches(con):
    result = con.execute("""
        with eligible as (select * from options where mid>0.125),
             calendar as (select date, lead(date) over(order by date) as next_day
                          from (select distinct date from eligible))
        select count(*), count(distinct a.date),
               countif(a.exdate!=b.exdate or a.strike!=b.strike or a.cp_flag!=b.cp_flag
                       or a.am_settlement!=b.am_settlement),
               max(abs((a.dte-(c.next_day-a.date))/365.0-b.tau))
        from eligible a join calendar c using(date)
        join eligible b on b.date=c.next_day and b.optionid=a.optionid
    """).fetchone()
    if result != (875333, 877, 0, 0.0):
        raise ValueError(f"Review matched-contract convention: {result}")
    print("Matched rows, dates, changed terms, max tenor error:", result)


def parity_overlap(con, target):
    """Flag term-level use of a K outside train and matches with a retained OTM quote."""
    with (target / "parity_overlap.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "sample",
                "terms",
                "terms_outside_tens",
                "terms_matching_held_key",
                "train_n",
                "train_n_outside_tens",
                "train_n_matching_held_key",
                "test_n",
                "test_n_matching_held_key",
                "terms_external_q",
            ]
        )
        for name, op in [("strict", ">"), ("inclusive", ">=")]:
            row = con.execute(f"""
                with terms as (
                    select date, exdate, am_settlement, parity_strike,
                           countif(strike%10=0) as train_n,
                           countif(strike%10<>0) as test_n,
                           countif(strike%10<>0 and strike=parity_strike)>0 as held_key
                    from options where mid {op} 0.125 group by all
                )
                select count(*), countif(parity_strike%10<>0), countif(held_key),
                       sum(train_n), sum(if(parity_strike%10<>0,train_n,0)),
                       sum(if(held_key,train_n,0)), sum(test_n), sum(if(held_key,test_n,0)),
                       countif(parity_strike is null)
                from terms
            """).fetchone()
            writer.writerow([name, *row])


def audit(panel=ROOT / "panel_spx", target=ROOT / "runs/data_audit"):
    con = duckdb.connect()
    con.execute("set threads=2")
    con.read_parquet(str(panel / "options.parquet")).create_view("options")
    controls = panel / "daily_extended.parquet"
    if controls.exists():
        con.read_parquet(str(controls)).create_view("days")
        joined = con.execute("""
          select count(*), count(distinct d.date), countif(d.r!=o.r or d.spx_close!=o.spx_close),
                 count(d.rvol_annual_proxy), count(d.tail_prob_proxy), count(d.spot_variance_proxy)
          from options o join days d using(date)
        """).fetchone()
        if joined != (1271354, 878, 0, 1271354, 1271354, 1271354):
            raise ValueError(f"Daily controls do not match the option data: {joined}")
        print("Rows joined to optional controls without mismatches:", joined[0])
    checks = con.execute("""
        select count(*), count(distinct (date,optionid)), count(distinct date),
               count(iv), countif(mid>0.125), countif(mid>0.125 and date<'2018-01-01'),
               countif(mid>0.125 and date>='2018-01-01')
        from options
    """).fetchone()
    print("N, unique keys, dates, IV, strict, 2016–17, 2018–19:", checks)
    if checks != (1271354, 1271354, 878, 1271354, 1267194, 604749, 662445):
        raise ValueError("Unexpected snapshot. Review before using the quoted results.")
    check_matches(con)
    groups = con.execute("""
        select case when moneyness<0.90 then 0 when moneyness<0.97 then 1
                    when moneyness<1.03 then 2 when moneyness<1.10 then 3 else 4 end as bucket,
               dte<=60 as short, count(*) as inclusive, countif(mid=0.125) as boundary,
               countif(mid>0.125) as strict_n, avg(100*iv) filter(mid>0.125) as mean_iv,
               stddev_samp(100*iv) filter(mid>0.125) as std_iv
        from options group by all order by bucket, short desc
    """).fetchall()
    target.mkdir(exist_ok=True, parents=True)
    parity_overlap(con, target)
    with (target / "table1_counts.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "group",
                "term",
                "paper_n",
                "inclusive_n",
                "at_boundary",
                "strict_n",
                "strict_minus_paper",
                "mean_iv_pp",
                "sd_iv_pp",
                "paper_mean_iv_pp",
                "paper_sd_iv_pp",
                "mean_gap_pp",
                "sd_gap_pp",
            ]
        )
        for idx, short, inclusive, boundary, strict, mean, std in groups:
            name, short_n, long_n = PUBLISHED[idx]
            original = short_n if short else long_n
            ref_mean, ref_sd = PAPER_IV[2 * idx + int(not short)]
            writer.writerow(
                [
                    name,
                    "short" if short else "long",
                    original,
                    inclusive,
                    boundary,
                    strict,
                    strict - original,
                    round(mean, 4),
                    round(std, 4),
                    ref_mean,
                    ref_sd,
                    round(mean - ref_mean, 4),
                    round(std - ref_sd, 4),
                ]
            )
    con.close()


if __name__ == "__main__":
    audit()
