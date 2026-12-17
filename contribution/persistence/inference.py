"""Paired daily inference for the two comparisons in this auxiliary experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from replication.inference import paired_test


def summarize(rows, sample, horizon):
    subset = [r for r in rows if r["sample"] == sample and int(r["horizon"]) == horizon]
    dates = [r["test"] for r in subset]
    if not dates or dates != sorted(set(dates)) or any(r["train"] >= r["test"] for r in subset):
        raise ValueError("Training dates must precede distinct, ordered testing dates")
    n = np.array([int(r["n"]) for r in subset])
    models = (
        ["bs", "ahbs", "nn3"]
        if sample == "surface"
        else ["ahbs", "nn3", "persistence", "nn3_target_spot"]
    )
    sse = {model: np.array([float(r[model]) for r in subset]) for model in models}
    if np.any(n <= 0) or any(not np.all(np.isfinite(s) & (s >= 0)) for s in sse.values()):
        raise ValueError("Expected positive counts and finite nonnegative squared errors")
    rmse = {key: np.sqrt(value.sum() / n.sum()) for key, value in sse.items()}
    out = dict(
        sample=sample, horizon=horizon, days=len(dates), option_days=int(n.sum()), ivrmse_pp=rmse
    )
    if horizon == 1:
        baseline = "ahbs" if sample == "surface" else "persistence"
        a, b = sse[baseline], sse["nn3"]
        out["baseline"] = baseline
        out["reduction_pct"] = 100 * (1 - rmse["nn3"] / rmse[baseline])
        out["primary"] = paired_test(a, b, n, 5)
        out["sensitivity"] = [paired_test(a, b, n, lag) for lag in (10, 21)]
        mask = np.array(["2018-02-05" not in (r["train"], r["test"]) for r in subset])
        out["without_feb5_train_or_test"] = paired_test(a[mask], b[mask], n[mask], 5)
        out["stress_diagnostic"] = {
            "dropped_date_pairs": int(sum(~mask)),
            "dropped_option_days": int(n[~mask].sum()),
            "share_of_net_sse_gain": (
                float((a - b)[~mask].sum() / (a - b).sum()) if (a - b).sum() != 0 else None
            ),
            "remaining_ivrmse_pp": {
                k: np.sqrt(s[mask].sum() / n[mask].sum()) for k, s in sse.items()
            },
        }
    return out


def analyze(folder):
    with (folder / "daily_sse.csv").open() as f:
        rows = list(csv.DictReader(f))
    surface = [summarize(rows, "surface", h) for h in (1, 5, 21)]
    matched = summarize(rows, "matched", 1)
    tests = sorted([surface[0]["primary"], matched["primary"]], key=lambda t: t["p"])
    tests[0]["p_holm"] = min(1.0, 2 * tests[0]["p"])
    tests[1]["p_holm"] = max(tests[0]["p_holm"], tests[1]["p"])
    summary = dict(surface=surface, matched=matched)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for item in [*surface, matched]:
        print(item["sample"], item["horizon"], item["ivrmse_pp"], item.get("primary", ""))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
