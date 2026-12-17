"""Rebuild overall error metrics and reconcile saved subgroup tables."""

from collections import defaultdict
from math import fsum
from statistics import median

from .samples import BRANCHES, CUT, Loss, compare, digest, pooled, require, rows

# Fixed transcription of the paper in replication/reference.py. The digest
# covers the labels and rounded published values, independent of our estimates.
BENCHMARK_SHA256 = "69e35adea18ca7d34506cfa544d08dfe29e43b2e6ec309d9b5457f5617724afa"
BUCKETS = (("DOTMC", "OTMC", "ATM", "OTMP", "DOTMP"), ("short", "long"))


def shape_errors(folder, dates):
    """Table 4B compares observed and fitted daily characteristics over all dates."""
    data = defaultdict(dict)
    for row in rows(folder / "characteristics.csv"):
        day = row["date"]
        group = data[row["model"], row["characteristic"]]
        require(day not in group and row["missing"] == "False", f"Missing or repeated shape {day}")
        require(row["period"] == ("test" if day >= CUT else "train"), f"Wrong split on {day}")
        delta = float(row["observed"]) - float(row["predicted"])
        group[day] = Loss(1, delta * delta, abs(delta))
    require(
        len(data) == 12 and all(sorted(group) == dates for group in data.values()),
        "Incomplete characteristic series",
    )
    return data


def check_pooled(row, sample, h5=False):
    n, rmse, mae = pooled(sample)
    compare(row, days=len(sample), mse_pp2=rmse * rmse)
    if h5:
        compare(row, n=n, ivrmse_pp=rmse, ivmae_pp=mae)
    else:
        compare(row, observations=n, rmse_pp=rmse, mae_pp=mae)


def check_buckets(groups):
    """The five moneyness bins and the two tenor bins separately partition all quotes."""
    for labels in BUCKETS:
        pieces = [groups[key] for key in labels]
        n = sum(int(r["observations"]) for r in pieces)
        mse = fsum(float(r["mse_pp2"]) * int(r["observations"]) for r in pieces) / n
        mae = fsum(float(r["mae_pp"]) * int(r["observations"]) for r in pieces) / n
        compare(groups["all"], observations=n, mse_pp2=mse, mae_pp=mae)


def verify_tables(source, series, dates):
    groups = defaultdict(dict)
    seen = set()
    cells = []
    for branch in BRANCHES:
        path = source / "replication" / branch
        shapes = shape_errors(path, dates) if branch.startswith("panel") else {}
        for row in rows(path / "metrics.csv"):
            h, model, group = row["horizon"], row["model"], row["group"]
            if row["period"] == "test" and row["unit"] == "quote":
                by_model = groups[h, model]
                require(group not in by_model, f"Repeated metric {h} {model} {group}")
                by_model[group] = row
                if group == "all":
                    check_pooled(row, series[h, model])
                    seen.add((h, model))
            if not row["paper_pp"]:
                continue
            if row["period"] == "whole":
                check_pooled(row, shapes[model, group])
            else:
                require(row["period"] == "test" and row["unit"] == "quote", "Invalid benchmark")
            paper, rmse = float(row["paper_pp"]), float(row["rmse_pp"])
            compare(row, difference_pp=rmse - paper, mse_pp2=rmse**2)
            number = 4 if h == "panel" else 2 if group == "all" else 3
            cells.append(
                dict(
                    table=number,
                    horizon=h,
                    group=group,
                    model=model,
                    period=row["period"],
                    days=row["days"],
                    observations=row["observations"],
                    paper_pp=paper,
                    rmse_pp=rmse,
                    difference_pp=rmse - paper,
                )
            )
    for parts in groups.values():
        check_buckets(parts)
    for row in rows(source / "contribution" / "h5" / "metrics.csv"):
        if row["sample"] in {"paired", "all"}:
            key = row["sample"], row["model"]
            require(key not in seen, f"Repeated H5 metric {key}")
            check_pooled(row, series[key], h5=True)
            seen.add(key)
    require(seen == set(series), "Missing metric")
    keys = [
        f"{r['horizon']}|{r['period']}|{r['group']}|{r['model']}|{r['paper_pp']:.2f}" for r in cells
    ]
    require(digest(keys) == BENCHMARK_SHA256, "Published values or table labels changed")
    return sorted(cells, key=lambda r: (r["table"], int(r["horizon"]) if r["table"] != 4 else 0))


def summarize(cells):
    summary = []
    for number, count in ((2, 96), (3, 112), (4, 72)):
        block = [r for r in cells if r["table"] == number]
        require(len(block) == count, f"Table {number} comparison is incomplete")
        for horizon in ["all", *dict.fromkeys(r["horizon"] for r in block)]:
            gaps = [
                abs(r["difference_pp"])
                for r in block
                if horizon == "all" or r["horizon"] == horizon
            ]
            summary.append(
                dict(
                    table=number,
                    horizon=horizon,
                    cells=len(gaps),
                    mean_abs_gap_pp=fsum(gaps) / len(gaps),
                    median_abs_gap_pp=median(gaps),
                    max_abs_gap_pp=max(gaps),
                    within_005_pp=sum(d <= 0.05 for d in gaps),
                    within_010_pp=sum(d <= 0.10 for d in gaps),
                )
            )
    return summary
