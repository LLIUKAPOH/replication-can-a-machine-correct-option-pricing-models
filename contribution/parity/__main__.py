"""Check the same AHBS + NN3 holdout with two estimates of dividend yield."""

import argparse
import csv
import json
from hashlib import sha256
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def baseline(root):
    """Standard Table 2 estimate, h=0 only. The new procedure changes q and both IVs."""
    data = {}
    for row in read_rows(root / "replication/depth/daily_sse.csv"):
        if row["horizon"] != "0" or row["model"] != "ahbs_nn3":
            continue
        if row["date"] in data or row["origin"] != row["date"]:
            raise ValueError("Duplicate or non-contemporaneous h=0 estimate")
        data[row["date"]] = row
    if len(data) != 878:
        raise ValueError("The standard arm must cover all 878 trading dates")
    return data


def rebuild(root):
    """Read only local forecasts of the daily H5 expert. No mixture or second fit."""
    from contribution.h5.daily import calendar, split
    from contribution.h5.fit import read_batches

    original = baseline(root)
    days = calendar()
    predictions = {}
    for early in (True, False):
        records, _ = read_batches(days, early)
        predictions.update(records)
    output = root / "contribution/parity/daily.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".pending")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("date", "n", "original_sse", "train_only_parity_sse"))
        for day in days:
            _, target = split(day)
            row = original[day.date]
            ids = target.quotes.ids.astype("<i8", copy=False).tobytes()
            if sha256(ids).hexdigest() != row["ids_sha256"] or int(row["n"]) != len(target.y):
                raise ValueError(f"Different held-out contracts on {day.date}")
            err = predictions[day.date] - target.y
            writer.writerow((day.date, len(err), row["sse"], float(err @ err)))
    temp.replace(output)


def summarize(root):
    """Verify both overlapping date ranges against the saved model-level aggregates."""
    original = baseline(root)
    paired = list(read_rows(root / "contribution/parity/daily.csv"))
    if [r["date"] for r in paired] != sorted(original):
        raise ValueError("Incomplete or repeated dates in the parity comparison")
    later = {
        r["date"]: r
        for r in read_rows(root / "contribution/h5/daily.csv")
        if r["sample"] == "all" and r["model"] == "ahbs_nn3"
    }
    if sorted(later) != sorted(original)[503:]:
        raise ValueError("Unexpected calendar for the daily H5 expert")
    for row in paired:
        date = row["date"]
        for key, checkpoint in (
            ("original_sse", original[date]),
            ("train_only_parity_sse", later.get(date)),
        ):
            value = float(row[key])
            if not isfinite(value) or value < 0:
                raise ValueError(f"Invalid squared error on {date}")
            if checkpoint is not None and (
                int(row["n"]) != int(checkpoint["n"])
                or not isclose(value, float(checkpoint["sse"]), rel_tol=1e-10, abs_tol=1e-12)
            ):
                raise ValueError(f"Parity checkpoint mismatch for {key} on {date}")
    n = sum(int(r["n"]) for r in paired)
    if n != 523670:
        raise ValueError("Unexpected number of held-out contracts")
    a, b = [
        sqrt(fsum(float(row[k]) for row in paired) / n)
        for k in ("original_sse", "train_only_parity_sse")
    ]
    return dict(
        days=len(paired),
        n=n,
        original_ivrmse_pp=a,
        train_only_ivrmse_pp=b,
        relative_change_pct=100 * (b / a - 1),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Use new local runs/replication and runs/private/h5 instead of saved aggregates",
    )
    args = p.parse_args()
    root = Path("runs" if args.rebuild else "results")
    if args.rebuild:
        rebuild(root)
    result = summarize(root)
    out = Path("runs/contribution/parity" if args.rebuild else "runs/verified")
    out.mkdir(parents=True, exist_ok=True)
    (out / "parity_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Parity | AHBS + NN3 | {result['days']} dates | "
        f"{result['original_ivrmse_pp']:.6f} -> {result['train_only_ivrmse_pp']:.6f} IV pp "
        f"({result['relative_change_pct']:+.3f}%)"
    )


if __name__ == "__main__":
    main()
