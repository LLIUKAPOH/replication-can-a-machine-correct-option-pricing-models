"""Post-estimation aggregation. Published cells never enter fitting or selection."""

import csv
from collections import defaultdict
from math import sqrt

from .data import CUT
from .inference import PRIMARY, comparison, default_design, inference, paired_arrays
from .reference import CATEGORIES, SHAPES, benchmark
from .storage import read_json, write_json


def table(path, records):
    if not records:
        return
    temp = path.with_suffix(".pending")
    with temp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def add(target, h, key, date, record):
    dates = target[h][key]
    if date in dates:
        raise ValueError(f"Duplicated evaluation {date}, {key}, {h}")
    dates[date] = record


def loss_summary(items):
    """Aggregate over common units. A missing group has zero weight, never zero loss."""
    used = [v for v in items if v["n"] > 0]
    n = sum(v["n"] for v in used)
    if not n:
        return None

    def total(field):
        return sum(v.get(field, 0) for v in used)

    mse = total("sse") / n
    pn = total("price_n")
    # Price aggregates are withheld if any IV is invalid. No favorable subsample.
    return dict(
        days=len(used),
        missing_days=len(items) - len(used),
        observations=n,
        mse_pp2=mse,
        rmse_pp=sqrt(mse),
        mae_pp=total("sae") / n,
        bias_pred_minus_market_pp=total("sum_error") / n,
        equal_day_rmse_pp=sqrt(sum(r["sse"] / r["n"] for r in used) / len(used)),
        equal_day_mae_pp=sum(r["sae"] / r["n"] for r in used) / len(used),
        nonpositive=total("nonpositive"),
        price_n=pn,
        price_rmse_points=sqrt(total("price_sse") / n) if pn == n else None,
        price_mae_points=total("price_sae") / n if pn == n else None,
        inside_bid_ask_share=total("inside") / n if pn == n else None,
        strike_pairs=total("strike_pairs"),
        strike_triples=total("strike_triples"),
        repeated_strike_rows=total("repeated_strike_rows"),
        monotonicity_violations=total("monotonicity_violations"),
        convexity_violations=total("convexity_violations"),
        monotonicity_violation_share=total("monotonicity_violations") / total("strike_pairs")
        if total("strike_pairs")
        else None,
        convexity_violation_share=total("convexity_violations") / total("strike_triples")
        if total("strike_triples")
        else None,
    )


def shape_loss(pair):
    if pair["observed"] is None or pair["predicted"] is None:
        return dict(n=0)
    gap = pair["predicted"] - pair["observed"]
    return dict(n=1, sse=gap * gap, sae=abs(gap), sum_error=gap)


def summaries(h, key, dated, sample, compare):
    rows = list(dated.values())
    if not rows:
        return []
    results = []

    def append(group, values, unit):
        stats = loss_summary(values)
        if stats is None:
            return
        can_compare = compare and (
            (sample == "whole" and unit == "daily") or (sample == "test" and unit == "quote")
        )
        ref = benchmark(h, key, group) if can_compare else None
        gap = stats["rmse_pp"] - ref if ref is not None else None
        results.append(
            dict(
                horizon=h,
                model=key,
                period=sample,
                group=group,
                unit=unit,
                **stats,
                paper_pp=ref,
                difference_pp=gap,
            )
        )

    if sample != "whole":
        append("all", rows, "quote")
        if "groups" in rows[0]:
            for category in CATEGORIES:
                append(category, [r["groups"][category] for r in rows], "quote")
    if h == "panel":
        for shape in SHAPES:
            append(shape, [shape_loss(r["shape"][shape]) for r in rows], "daily")
    return results


def additional_pairs(h, models):
    """Unadjusted descriptive gains only. Never add hypotheses after seeing results."""
    pairs = []
    if h == "panel":
        for model in ("bs", "heston"):
            pairs += [(model, model + "_nn3"), (model + "_nn3", model + "_nn3f")]
            pairs += [
                (name, model + "_nn3f")
                for name in models
                if name.startswith(model + "_") and name not in (model + "_nn3", model + "_nn3f")
            ]
    else:
        pairs += [(key.split("_nn")[0], key) for key in models if "_nn" in key]
        pairs += [("spline", "ahbs_nn3"), ("bs_nn3", "ahbs_nn3")]
    output = []
    for a, b in pairs:
        if a in models and b in models:
            _, n, x, y, u, v = paired_arrays(models[a], models[b], len(models[a]))
            output.append(dict(horizon=h, baseline=a, alternative=b, **comparison(n, x, y, u, v)))
    return output


def build(cfg, paths, out):
    is_panel = cfg.stage == "panel"
    scores = defaultdict(lambda: defaultdict(dict))
    feature_rows, daily, shapes, numerical = [], [], [], []
    for path in paths:
        part = read_json(path)
        for feature, result in part.get("importance", {}).items():
            feature_rows.append(dict(model=part["name"], feature=feature, **result))
        for row in part["rows"]:
            date = row["test"]
            h = "panel" if is_panel else row["horizon"]
            origin = row.get("origin", "")
            if not is_panel and ((h == 0 and date != origin) or (h > 0 and date <= origin)):
                raise ValueError("Invalid temporal split")
            if "heston_diagnostics" in row:
                numerical.append(
                    dict(origin=origin, date=date, horizon=h, **row["heston_diagnostics"])
                )
            for key, record in row["predictions"].items():
                record.update(
                    flagged=row.get("flagged", False),
                    origin=origin,
                    control_date=row.get("control_date", ""),
                )
                add(scores, h, key, date, record)
                scalars = {k: v for k, v in record.items() if k not in ("groups", "shape")}
                daily.append(dict(model=key, horizon=h, date=date, **scalars))
                for name, pair in record.get("shape", {}).items():
                    shapes.append(
                        dict(
                            model=key,
                            date=date,
                            period="test" if date >= CUT else "train",
                            characteristic=name,
                            **pair,
                            missing=not shape_loss(pair)["n"],
                        )
                    )

    metrics, gains = [], []
    primary = {}
    for h, models in scores.items():
        held = {}
        for key, dated in models.items():
            compare = (
                not cfg.pilot
                and (not is_panel or cfg.timing == "current")
                and (is_panel or cfg.parity == "standard")
            )
            if is_panel:
                metrics.extend(summaries(h, key, dated, "whole", compare))
                test = {d: r for d, r in dated.items() if d >= CUT}
                unflagged = {d: r for d, r in test.items() if not r["flagged"]}
                normal = {d: r for d, r in test.items() if d != "2018-02-05"}
                metrics.extend(summaries(h, key, unflagged, "test_unflagged", False))
                metrics.extend(summaries(h, key, normal, "test_ex_stress", False))
            else:
                test = dated
            if not cfg.pilot:
                expected = 375 if is_panel else 878 - h
                if len(test) != expected:
                    raise ValueError(f"Incomplete test for {key} at {h}")
            metrics.extend(summaries(h, key, test, "test", compare))
            held[key] = test
            if is_panel or h == 1:
                primary[key] = test
        gains.extend(additional_pairs(h, held))

    tests, diagnostics = ([], []) if cfg.pilot else inference(cfg, primary)
    table(out / "daily_sse.csv", daily)
    table(out / "metrics.csv", metrics)
    table(out / "gains.csv", gains)
    table(out / "hypotheses.csv", tests)
    table(out / "sensitivity.csv", diagnostics)
    table(out / "characteristics.csv", shapes)
    table(out / "heston_numerics.csv", numerical)
    table(out / "importance.csv", feature_rows)
    primary_tests = [r for r in tests if r["primary"] and r["status"] == "ok"]
    names = [r["hypothesis"] for r in primary_tests]
    h3 = [r["alternative_better_5pct"] for r in primary_tests if r["hypothesis"] in ("H3a", "H3b")]
    write_json(
        out / "coverage.json",
        dict(
            pilot=bool(cfg.pilot),
            default_design=default_design(cfg),
            primary_lag=5,
            planned=[name for name, _, _ in PRIMARY[cfg.stage]],
            estimated_primary=names,
            family_complete=len(names) == len(PRIMARY[cfg.stage]),
            h3_both_edges_supported=all(h3) if len(h3) == 2 else None,
            missing_shape_rule="Available dates only. See characteristics.csv for all missing days.",
            missing_shape_model_dates=sum(r["missing"] for r in shapes),
            nonpositive_forecasts=sum(row["nonpositive"] for row in daily),
            price_floor_predictions=sum(r["price_floor_rows"] for r in numerical),
        ),
    )
