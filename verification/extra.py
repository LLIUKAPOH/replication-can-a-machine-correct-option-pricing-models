"""Offline checks kept outside the nine primary comparisons."""

import json
from math import fsum, sqrt
from pathlib import Path

from .inference import holm, paired
from .samples import CUT, Loss, compare, require, rows


def check_table1(root):
    counts = list(rows(root / "table1_counts.csv"))
    require(len(counts) == 10, "Incomplete Table 1")
    for key, total in (("paper_n", 1267191), ("strict_n", 1267194), ("at_boundary", 4160)):
        require(sum(int(r[key]) for r in counts) == total, f"Incorrect Table 1 count for {key}")
    for row in counts:
        require(
            int(row["inclusive_n"]) - int(row["at_boundary"]) == int(row["strict_n"]),
            "Inconsistent price cutoff",
        )
    for name, expected in (("options_review", 283768), ("options_train_parity", 0)):
        report = json.loads((root / f"{name}.parity.json").read_text(encoding="utf-8"))
        check = report["post_bounds"]["strict"]
        require(
            (check["train_quotes"], check["train_quotes_using_test_mid"]) == (743524, expected),
            f"Unexpected parity overlap for {name}",
        )


def check_persistence(root, output):
    """Rebuild the two-test family separately for each sensitivity scenario."""
    import csv

    records = []
    for scenario in ("strict_42", "strict_123", "inclusive_42"):
        folder = root / scenario
        raw = [r for r in rows(folder / "daily_sse.csv") if r["horizon"] == "1"]
        stored = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        tests = {}
        for sample, base in (("surface", "ahbs"), ("matched", "persistence")):
            selected = [r for r in raw if r["sample"] == sample]
            dates = [r["test"] for r in selected]
            require(len(dates) == 877 and dates == sorted(set(dates)), "Wrong auxiliary calendar")
            require(all(r["train"] < r["test"] for r in selected), "Temporal overlap")

            def series(model):
                # This early experiment recorded only SSE. MAE is not reported.
                return {r["test"]: Loss(int(r["n"]), float(r[model]), 0.0) for r in selected}

            t = paired(series(base), series("nn3"))
            tests[sample] = t
            saved = stored["matched"] if sample == "matched" else stored["surface"][0]
            compare(saved["primary"], **{k: t[k] for k in ("p", "z", "se", "delta_mse")})
            compare(
                saved["ivrmse_pp"],
                **{base: t["baseline_ivrmse_pp"], "nn3": t["alternative_ivrmse_pp"]},
            )
        adjusted = holm({key: t["p"] for key, t in tests.items()})
        for name, t in tests.items():
            saved = stored["matched"] if name == "matched" else stored["surface"][0]
            compare(saved["primary"], p_holm=adjusted[name])
            records.append(
                dict(
                    scenario=scenario,
                    sample=name,
                    base=saved["baseline"],
                    days=t["days"],
                    n=t["n"],
                    base_ivrmse_pp=t["baseline_ivrmse_pp"],
                    nn3_ivrmse_pp=t["alternative_ivrmse_pp"],
                    rmse_reduction_pct=t["reduction_pct_of_baseline"],
                    delta_mse_pp2=t["delta_mse"],
                    se_pp2=t["se"],
                    z=t["z"],
                    p=t["p"],
                    p_holm_within_run=adjusted[name],
                    lo_pp2=t["ci_lo_pp2"],
                    hi_pp2=t["ci_hi_pp2"],
                )
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def check_vix(root):
    records = [r for r in rows(root / "daily_sse.csv") if r["date"] >= CUT]
    metrics = [
        r for r in rows(root / "metrics.csv") if r["group"] == "all" and r["period"] == "test"
    ]
    require(len(metrics) == 6, "Missing VIX pilot models")
    reference = {}
    for r in metrics:
        subset = [t for t in records if t["model"] == r["model"]]
        require(len(subset) == len({t["date"] for t in subset}) == 33, "Wrong VIX pilot calendar")
        for t in subset:
            signature = t["n"], t["ids_sha256"], t["target_sha256"]
            require(reference.setdefault(t["date"], signature) == signature, "Unpaired VIX pilot")
        n = sum(int(t["n"]) for t in subset)
        compare(r, observations=n, rmse_pp=sqrt(fsum(float(t["sse"]) for t in subset) / n))
    require(len(reference) == 33, "VIX pilot samples differ")


if __name__ == "__main__":
    source = Path("results")
    check_table1(source / "data")
    check_persistence(source / "contribution/persistence", Path("runs/verified/robustness.csv"))
    check_vix(source / "contribution/vix_pilot")
    print("Дополнительно сверены таблица 1, три сценария для одинаковых контрактов и пилот VIX.")
