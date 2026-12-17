"""One locked late-period comparison. Only aggregate metrics leave the experiment."""

import csv
from collections import defaultdict
from math import sqrt

import numpy as np

from replication.data import CUT, masks
from replication.inference import adjust, comparison, diagnostics, paired_test
from replication.metrics import score

from .batch import save_json
from .convergence import CHECK, load_continued
from .daily import HERE, calendar, checksum
from .fit import FROZEN, OUT, cross_sections, load_gate

BASES = ("ahbs_nn3", "linear", "fixed")
PREDICTORS = (*BASES, "adaptive", "continued")
PRIMARY = "paired"


def write_csv(path, rows):
    temp = path.with_suffix(".writing")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def segments(day, d):
    yield "all", np.ones(len(d.covered), dtype=bool)
    yield PRIMARY, d.covered
    yield "no_pair", ~d.covered
    yield "gap10", d.gap == 10
    yield "gap11_20", (d.gap > 10) & (d.gap <= 20)
    yield "gap_gt20", d.gap > 20
    for name, subset in masks(day.x).items():
        yield name, subset & d.covered


def evaluate_day(target, d, model, continued):
    if target.date < CUT:
        raise ValueError("Training day in test metrics")
    w = model.weights(d.x)
    forecasts = dict(
        ahbs_nn3=d.nn,
        linear=d.local,
        fixed=d.mixture(model.fixed),
        adaptive=d.mixture(w),
        continued=d.mixture(continued.weights(d.x)),
    )
    weight = np.full(len(d.nn), np.nan)
    weight[d.covered] = w
    for scope, use in segments(target, d):
        if not use.any():
            continue
        sample = target.subset(use)
        stats = {key: score(sample, pred[use]) for key, pred in forecasts.items()}
        if len({(s["n"], s["ids_sha256"], s["target_sha256"]) for s in stats.values()}) != 1:
            raise ValueError("Unmatched target rows")
        observed = weight[use & d.covered]
        yield scope, stats, observed


def ratio(a, b):
    return float(a / b) if b else None


def summarize(scope, model, records):
    def total(name):
        return sum(r[name] for r in records)

    n, priced = total("n"), total("price_n")
    return dict(
        sample=scope,
        model=model,
        days=len(records),
        n=n,
        mse_pp2=total("sse") / n,
        ivrmse_pp=sqrt(total("sse") / n),
        ivmae_pp=total("sae") / n,
        bias_pp=total("sum_error") / n,
        equal_day_ivrmse_pp=sqrt(np.mean([r["sse"] / r["n"] for r in records])),
        nonpositive=total("nonpositive"),
        priced=priced,
        price_rmse_points=sqrt(total("price_sse") / priced) if priced else None,
        price_mae_points=ratio(total("price_sae"), priced),
        inside_bid_ask_share=ratio(total("inside"), priced),
        strike_pairs=total("strike_pairs"),
        strike_triples=total("strike_triples"),
        monotonicity_violations=total("monotonicity_violations"),
        convexity_violations=total("convexity_violations"),
        monotonicity_share=ratio(total("monotonicity_violations"), total("strike_pairs")),
        convexity_share=ratio(total("convexity_violations"), total("strike_triples")),
    )


def tests(records, alternative, dates, scope):
    if not (len(dates) == len(records) == 375 and dates == sorted(set(dates))):
        raise ValueError("Need 375 ordered, distinct evaluation dates")

    def values(model, key):
        return np.asarray([row[model][key] for row in records], float)

    n = values(alternative, "n")
    y, v = values(alternative, "sse"), values(alternative, "sae")
    results, stability = [], []
    for ref in BASES:
        if not np.array_equal(n, values(ref, "n")):
            raise ValueError("Unequal quote counts")
        x, u = values(ref, "sse"), values(ref, "sae")
        common = dict(
            sample=scope, reference=ref, alternative=alternative, **comparison(n, x, y, u, v)
        )
        if scope == PRIMARY:
            stability.append(dict(**common, **diagnostics(dates, dates, n, x, y, u, v)))
        for lag in (5, 10, 21):
            t = paired_test(x, y, n, lag)
            lo, hi = t.pop("ci95")
            results.append(
                dict(
                    **common,
                    main=(lag == 5 and alternative == "adaptive" and scope == PRIMARY),
                    **t,
                    low95_pp2=lo,
                    high95_pp2=hi,
                )
            )
    for lag in (5, 10, 21):
        group = [t for t in results if t["lag"] == lag]
        adjust(group, len(BASES))
        for t in group:
            t["supports_gain"] = bool(t["reject_5pct"] and t["delta_mse"] > 0)
    return results, stability


def main():
    frozen, continued = load_gate(), load_continued()
    print("Frozen gate hashes", checksum(FROZEN), checksum(CHECK), flush=True)
    book, weights = defaultdict(list), defaultdict(list)
    dates, by_day, fitting = [], [], []
    for target, d, detail in cross_sections(calendar(), early=False):
        dates.append(target.date)
        fitting.append(detail)
        for scope, stats, w in evaluate_day(target, d, frozen, continued):
            book[scope].append(stats)
            if len(w):
                weights[scope].append(w)
            if scope in (PRIMARY, "all"):
                for key, stat in stats.items():
                    by_day.append(dict(date=target.date, sample=scope, model=key, **stat))
    if dates[0] != CUT or dates[-1] != "2019-06-28":
        raise ValueError("Unexpected evaluation dates")
    summaries = [
        summarize(scope, label, [row[label] for row in rows])
        for scope, rows in book.items()
        for label in PREDICTORS
    ]
    counts = {row["sample"]: row["n"] for row in summaries if row["model"] == "adaptive"}
    expected = {
        "all": 270920,
        PRIMARY: 257432,
        "no_pair": 13488,
        "gap10": 146816,
        "gap11_20": 29381,
        "gap_gt20": 81235,
    }
    if any(counts[key] != n for key, n in expected.items()):
        raise ValueError(f"Unexpected bracket counts {counts}")
    wstats = []
    for scope, vectors in weights.items():
        w = np.concatenate(vectors)
        wstats.append(
            dict(
                sample=scope,
                n=len(w),
                mean=float(w.mean()),
                p10=np.quantile(w, 0.10),
                median=np.median(w),
                p90=np.quantile(w, 0.90),
                share_nn_gt_half=np.mean(w > 0.5),
                fixed=frozen.fixed,
            )
        )
    rows, stability = [], []
    for sample in (PRIMARY, "all"):
        for alternative in ("adaptive", "continued"):
            t, s = tests(book[sample], alternative, dates, sample)
            rows.extend(t)
            stability.extend(s)
    primary = [r for r in rows if r["main"]]
    if len(primary) != 3:
        raise ValueError("Incorrect primary family")
    outputs = {
        "metrics": summaries,
        "weights": wstats,
        "tests": rows,
        "primary": primary,
        "robustness": stability,
        "daily": by_day,
        "daily_fits": fitting,
    }
    for name, data in outputs.items():
        write_csv(OUT / (name + ".csv"), data)
    report = dict(
        dates=[dates[0], dates[-1]],
        test_days=len(dates),
        counts=counts,
        h5=all(t["supports_gain"] for t in primary),
        fixed=frozen.fixed,
        converged_primary=frozen.fit_info["converged"],
        converged_sensitivity=continued.fit_info["converged"],
        files={
            p.name: checksum(p)
            for p in [FROZEN, CHECK, *(OUT / (name + ".csv") for name in outputs)]
        },
        analysis_code={p.name: checksum(p) for p in sorted(HERE.glob("*.py"))},
    )
    save_json(OUT / "summary.json", report)
    for t in primary:
        print(
            t["reference"],
            t["baseline_ivrmse_pp"],
            t["alternative_ivrmse_pp"],
            "pct",
            t["reduction_pct_of_baseline"],
            "z",
            t["z"],
            "pHolm",
            t["holm_p"],
        )
    print("H5", report["h5"], "quoted", counts["all"], "bracketed", counts[PRIMARY])


if __name__ == "__main__":
    main()
