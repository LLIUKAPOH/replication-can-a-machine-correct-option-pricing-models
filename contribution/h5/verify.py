"""Independent checks of the assembled forecasts and tests, plus marked diagnostics."""

import csv
import io
import json
from math import erfc, sqrt
from types import SimpleNamespace
from zipfile import ZipFile

import duckdb
import numpy as np

from replication.data import TENS
from replication.inference import adjust, paired_test
from replication.surface import fit_split

from .batch import SLOTS, read_forecast, save_json
from .daily import Spec, calendar, checksum, split
from .evaluate import BASES, write_csv
from .fit import OUT, archive_path, cross_sections, load_gate


def verify_baseline(days):
    """Compare full 1000-step fits against the repository code on several dates."""
    checked = []
    cfg = SimpleNamespace(
        **vars(Spec()),
        inner=False,
        inner_control=False,
        models=("ahbs",),
        depths=(3,),
        spline=False,
    )
    for i, day in enumerate(days):
        if day.date not in {"2016-01-04", "2018-02-05", "2019-06-28"}:
            continue
        slot = SLOTS[i % len(SLOTS)]
        with ZipFile(archive_path(slot)) as z:
            pred, info = read_forecast(io.BytesIO(z.read(day.date + ".npz")), day)
        train, target = split(day)
        results, state = fit_split(train, [(0, target)], cfg)
        if info["parameter_hash"] != state["ahbs_nn3"]["parameter_sha256"]:
            raise AssertionError(f"Date-specific NN3 parameters disagree on {day.date}")
        ref = results[0]["predictions"]["ahbs_nn3"]
        np.testing.assert_allclose(np.sum((pred - target.y) ** 2), ref["sse"], rtol=1e-12)
        checked.append(
            dict(date=day.date, slot=slot, n=len(pred), sse=ref["sse"], parameter_match=True)
        )
    if len(checked) != 3:
        raise AssertionError("Reference dates are missing")
    return checked


def verify_local(records):
    """Rebuild the local benchmark independently with SQL window functions."""
    sql = """
    with q as (
        select date, exdate, am_settlement, cp_flag, strike as k, strike%10=0 as seen,
               100*iv as y, if(strike%10=0,struct_pack(k:=strike, y:=100*iv),null) as obs
        from read_parquet(?) where mid>0.125 and date>=date '2018-01-02'
    ), brackets as (
        select date,k,seen,y,
            last_value(obs ignore nulls) over
                (partition by date,exdate,am_settlement,cp_flag order by k
                 rows between unbounded preceding and current row) as l,
            first_value(obs ignore nulls) over
                (partition by date,exdate,am_settlement,cp_flag order by k
                 rows between current row and unbounded following) as r
        from q
    )
    select date,count(*),sum((((r.k-k)*l.y+(k-l.k)*r.y)/(r.k-l.k)-y)^2)
    from brackets where not seen and l is not null and r is not null
    group by date order by date
    """
    with duckdb.connect(config={"threads": 2}) as db:
        independent = db.execute(sql, [str(TENS)]).fetchall()
    if len(independent) != 375:
        raise ValueError("SQL calendar mismatch")
    diffs = []
    for day, n, sse in independent:
        linear = records[str(day)]["linear"]
        if n != int(linear["n"]):
            raise ValueError(f"Different interpolation support on {day}")
        diffs.append(abs(sse - float(linear["sse"])))
    if max(diffs) > 1e-8:
        raise ArithmeticError("Linear interpolator check failed")
    return dict(days=len(diffs), max_abs_sse_diff=max(diffs))


def verify_hac(records):
    """Use an explicit Bartlett covariance matrix rather than the lag loop."""
    with (OUT / "primary.csv").open() as f:
        primary = {r["reference"]: r for r in csv.DictReader(f)}
    pvals, n_dates = {}, len(records)
    lags = np.arange(n_dates)
    kernel = np.maximum(0.0, 1.0 - np.abs(lags[:, None] - lags[None, :]) / 6.0)
    daily = list(records.values())
    n = np.array([float(t["adaptive"]["n"]) for t in daily])
    for key in BASES:
        diff = np.array([float(t[key]["sse"]) - float(t["adaptive"]["sse"]) for t in daily])
        effect = diff.sum() / n.sum()
        centered = diff - n * effect
        se = sqrt(centered @ kernel @ centered) / n.sum()
        z = effect / se
        pvals[key] = erfc(abs(z) / sqrt(2))
        for col, value in [("se", se), ("z", z), ("p", pvals[key]), ("delta_mse", effect)]:
            np.testing.assert_allclose(value, float(primary[key][col]), rtol=1e-10)
    ordered = sorted(pvals, key=pvals.get)
    holm = np.minimum(
        1.0, np.maximum.accumulate([pvals[k] * (3 - j) for j, k in enumerate(ordered)])
    )
    for key, p in zip(ordered, holm):
        np.testing.assert_allclose(p, float(primary[key]["holm_p"]), rtol=1e-10)
    return dict(contrasts=len(ordered), lag=5, explicit_hac_and_holm=True)


def by_group(days):
    """Exploratory follow-up. Never used for gate selection or H5 decisions."""
    labels = ("gap10", "gap11_20", "gap_gt20", "short", "long")
    groups = {k: [] for k in labels}
    frozen = load_gate()
    for target, d, _ in cross_sections(days, early=False):
        pred = d.mixture(frozen.weights(d.x))
        short = np.rint(target.x[:, 1] * 365) <= 60
        masks = (d.gap == 10, (d.gap > 10) & (d.gap <= 20), d.gap > 20, short, ~short)
        for key, use in zip(labels, masks):
            ix = use & d.covered
            e0 = (d.local - target.y)[ix]
            e1 = (pred - target.y)[ix]
            groups[key].append((len(e0), e0 @ e0, e1 @ e1))
    results = []
    for key, rows in groups.items():
        n, a, b = np.asarray(rows).T
        if len(n) != 375 or np.any(n <= 0):
            raise ValueError(f"Missing date for {key}")
        stats = paired_test(a, b, n, 5)
        lo, hi = stats.pop("ci95")
        results.append(
            dict(
                group=key,
                exploratory=True,
                n=int(n.sum()),
                days=len(n),
                linear_ivrmse_pp=sqrt(a.sum() / n.sum()),
                adaptive_ivrmse_pp=sqrt(b.sum() / n.sum()),
                reduction_pct=100 * (1 - sqrt(b.sum() / a.sum())),
                low95_pp2=lo,
                high95_pp2=hi,
                **stats,
            )
        )
    adjust(results, len(labels))
    write_csv(OUT / "segments_exploratory.csv", results)
    return len(results)


def main():
    data = json.loads((OUT / "summary.json").read_text())
    for name, digest in data["files"].items():
        if checksum(OUT / name) != digest:
            raise ValueError(f"Changed results {name}")
    records = {}
    with (OUT / "daily.csv").open() as f:
        for r in csv.DictReader(f):
            if r["sample"] == "paired":
                records.setdefault(r["date"], {})[r["model"]] = r
    days = calendar()
    checks = dict(
        baseline=verify_baseline(days),
        linear=verify_local(records),
        primary=verify_hac(records),
        exploratory_groups=by_group(days),
    )
    save_json(OUT / "verification.json", checks)
    print(checks)


if __name__ == "__main__":
    main()
