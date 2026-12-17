"""Independent daily forecasts. Each of three date partitions can resume separately."""

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from replication.data import TENS

from .daily import PRIVATE, ROOT, Spec, calendar, checksum, predict, split

SLOTS = (3, 4, 5)
DEPENDENCIES = (
    "contribution/h5/daily.py",
    "contribution/h5/batch.py",
    "replication/baselines.py",
    "replication/network.py",
    "replication/data.py",
)


def settings():
    return dict(
        spec=asdict(Spec()),
        panel=checksum(TENS),
        python=platform.python_version(),
        libraries={k: version(k) for k in ("numpy", "scipy", "duckdb")},
        code={name: checksum(ROOT / name) for name in DEPENDENCIES},
    )


def dates_for(days, slot):
    return days[SLOTS.index(slot) :: len(SLOTS)]


def path_for(folder, day):
    return folder / (day.date + ".npz")


def forecast_job(job):
    day, folder = job
    train, hidden = split(day)
    nn, info = predict(train, hidden.x)
    path = path_for(folder, day)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            ids=hidden.quotes.ids,
            nn=nn,
            date=day.date,
            parameter_hash=info["parameter_sha256"],
            seed=info["seed"],
            iterations=info["attempts"],
            accepted=info["accepted"],
            n_train=len(train.y),
        )
    tmp.replace(path)
    return day.date


def read_forecast(source, day):
    train, hidden = split(day)
    with np.load(source, allow_pickle=False) as record:
        yhat = record["nn"]
        if (
            str(record["date"]) != day.date
            or int(record["n_train"]) != len(train.y)
            or int(record["seed"]) != Spec.seed + int(day.date.replace("-", ""))
            or not np.array_equal(record["ids"], hidden.quotes.ids)
            or yhat.shape != hidden.y.shape
            or not np.isfinite(yhat).all()
            or not 0 < int(record["accepted"]) <= int(record["iterations"]) <= Spec.steps
        ):
            raise ValueError(f"Incompatible checkpoint {day.date}")
        detail = {
            k: record[k].item()
            for k in ("date", "seed", "iterations", "accepted", "parameter_hash", "n_train")
        }
    return yhat, detail


def save_json(path, obj):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def batch(slot, workers, all_days=None):
    started = time.monotonic()
    days = dates_for(calendar() if all_days is None else all_days, slot)
    folder = PRIVATE / f"slot{slot}"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "settings.json"
    expected = dict(slot=slot, dates=[d.date for d in days], settings=settings())
    archive = PRIVATE / f"slot{slot}.zip"
    if archive.exists():
        with ZipFile(archive) as z:
            if json.loads(z.read("settings.json")) != expected or z.testzip() is not None:
                raise ValueError(f"Corrupt or incompatible H5 archive {archive.name}")
            members = ["settings.json", *(d.date + ".npz" for d in days)]
            if sorted(z.namelist()) != sorted(members):
                raise ValueError(f"Incomplete H5 archive {archive.name}")
        print(f"Reusing verified {archive.name}", flush=True)
        return
    if config.exists():
        if json.loads(config.read_text()) != expected:
            raise ValueError("Existing forecasts have different settings")
    elif any(folder.glob("*.npz")):
        raise ValueError("Forecasts with missing metadata")
    else:
        save_json(config, expected)
    todo = []
    for day in days:
        path = path_for(folder, day)
        if path.exists():
            read_forecast(path, day)
        else:
            todo.append((day, folder))
    done = len(days) - len(todo)
    print(f"slot {slot} ready {done}/{len(days)} workers={workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for date in pool.map(forecast_job, todo, chunksize=1):
            done += 1
            if done % 10 == 0 or done in (1, len(days)):
                print(
                    f"{date} {done}/{len(days)} elapsed={time.monotonic() - started:.1f}s",
                    flush=True,
                )
    tmp = archive.with_suffix(".writing")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        z.write(config, config.name)
        for day in days:
            path = path_for(folder, day)
            read_forecast(path, day)
            z.write(path, path.name)
    with ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist()) != len(days) + 1:
            raise IOError("Corrupt daily archive")
    tmp.replace(archive)
    print(f"DONE {slot} {len(days)} {checksum(archive)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=int, choices=SLOTS)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    batch(args.slot, args.workers)
