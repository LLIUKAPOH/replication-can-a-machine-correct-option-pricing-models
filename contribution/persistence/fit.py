"""Daily surface transfer and a strictly prior-information benchmark on matched contracts."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np

from replication.baselines import quadratic

from .inference import analyze
from .network import fit_correction

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (1, 5, 21)


def load_dates(path, inclusive):
    import duckdb

    threshold = ">=" if inclusive else ">"
    rows = duckdb.execute(
        f"""
        select date, optionid, moneyness, tau, 100*iv as target, strike
        from read_parquet(?) where mid {threshold} 0.125 order by date, optionid
    """,
        [str(path)],
    ).fetchnumpy()
    dates, offsets = np.unique(rows["date"], return_index=True)
    days = []
    for day, first, end in zip(dates, offsets, [*offsets[1:], len(rows["date"])]):
        s = slice(first, end)
        features = np.column_stack((rows["moneyness"][s], rows["tau"][s]))
        ids = rows["optionid"][s]
        if np.any(np.diff(ids) <= 0):
            raise ValueError(f"Repeated option ID on {day}")
        days.append((str(day)[:10], ids, features, rows["target"][s], rows["strike"][s]))
    return days


def scores(train_date, test_date, horizon, sample, observed, predictions):
    row = dict(train=train_date, test=test_date, horizon=horizon, sample=sample, n=len(observed))
    for model, forecast in predictions.items():
        error = observed - forecast
        if not np.all(np.isfinite(error)):
            raise ArithmeticError(f"Non-finite error for {model} on {train_date}")
        row[model] = float(error @ error)
    return row


def evaluate(job):
    train, targets, seed, steps = job
    day, ids, x, y, strikes = train
    design = quadratic(x)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    day_seed = seed + int(day.replace("-", ""))
    correction = fit_correction(x, y - design @ coef, day_seed, steps)
    result = []
    for h, target in targets:
        future, next_ids, next_x, next_y, next_strikes = target
        base = quadratic(next_x) @ coef
        corrected = base + correction(next_x)
        result.append(
            scores(
                day, future, h, "surface", next_y, {"bs": y.mean(), "ahbs": base, "nn3": corrected}
            )
        )
        if h != 1:
            continue
        # Match only for evaluation. The feature used for the forward-looking
        # comparison is today's spot / strike, with the known remaining tenor.
        _, old, new = np.intersect1d(ids, next_ids, assume_unique=True, return_indices=True)
        if not np.array_equal(strikes[old], next_strikes[new]):
            raise ValueError(f"Strike changed on {future}")
        fixed_x = np.column_stack([x[old, 0], next_x[new, 1]])
        fixed_base = quadratic(fixed_x) @ coef
        fixed_corrected = fixed_base + correction(fixed_x)
        result.append(
            scores(
                day,
                future,
                h,
                "matched",
                next_y[new],
                {
                    "ahbs": fixed_base,
                    "nn3": fixed_corrected,
                    "persistence": y[old],
                    "nn3_target_spot": corrected[new],
                },
            )
        )
    return result


def write_rows(path, columns, data):
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(data)
    pending.replace(path)


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh output directory: {args.output}")
    if not args.panel.is_file():
        raise SystemExit("Missing option panel. See data/README.md")
    start = time.monotonic()
    days = load_dates(args.panel, args.inclusive)
    count = len(days) - 1
    if args.limit:
        count = min(count, args.limit)
    jobs = (
        (days[i], [(h, days[i + h]) for h in HORIZONS if i + h < len(days)], args.seed, args.steps)
        for i in range(count)
    )
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i, scores_today in enumerate(workers.map(evaluate, jobs, chunksize=2), 1):
            rows.extend(scores_today)
            if i % 50 == 0 or i == count:
                print(f"{i}/{count} dates, {time.monotonic() - start:.1f}s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = [
        "train",
        "test",
        "horizon",
        "sample",
        "n",
        "bs",
        "ahbs",
        "nn3",
        "persistence",
        "nn3_target_spot",
    ]
    write_rows(args.output / "daily_sse.csv", columns, ([r.get(c) for c in columns] for r in rows))
    settings = dict(
        seed=args.seed,
        steps=args.steps,
        inclusive=args.inclusive,
        origins=count,
        first=days[0][0],
        last=days[count][0],
        workers=args.workers,
        seconds=round(time.monotonic() - start, 1),
    )
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=ROOT / "panel_spx/options.parquet")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Number of training dates for a smoke run")
    parser.add_argument("--inclusive", action="store_true", help="Use mid >= 1/8 instead of > 1/8")
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("steps, workers and limit must be positive")
    run(args)
    if args.limit is None:
        analyze(args.output)
