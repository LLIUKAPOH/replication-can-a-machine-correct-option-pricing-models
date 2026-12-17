"""Check paired samples and pool losses by the number of contracts."""

import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from math import fsum, isclose, isfinite, sqrt
from typing import NamedTuple

# Hash of the sorted ISO dates separated by LF, without a trailing newline.
CALENDAR_SHA256 = "c41b7d7dc9f9d4ad3ff754149835db3a676cb445406f0fba7be4d78fb21bfda5"
CUT = "2018-01-02"
BRANCHES = ("depth", "structural_depth", "panel_bs", "panel_heston")
COUNTS = {
    "0": 523670,
    "1": 1265938,
    "5": 1261148,
    "21": 1242400,
    "panel": 662445,
    "all": 270920,
    "paired": 257432,
}
H5_MODELS = ("ahbs_nn3", "linear", "fixed", "adaptive", "continued")


class Loss(NamedTuple):
    n: int
    sse: float
    sae: float


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(record, **expected):
    for field, value in expected.items():
        # A conventional absolute tolerance would mistake tiny p-values for zero.
        atol = 0 if field in {"p", "holm_p", "holm_all_six_p"} else 1e-12
        observed = float(record[field])
        require(
            isfinite(observed) and isclose(observed, value, rel_tol=2e-8, abs_tol=atol),
            f"{field}: {observed} != {value}",
        )


def digest(lines):
    return sha256("\n".join(sorted(lines)).encode()).hexdigest()


def pooled(series):
    n = sum(v.n for v in series.values())
    mse = fsum(v.sse for v in series.values()) / n
    mae = fsum(v.sae for v in series.values()) / n
    return n, sqrt(mse), mae


def load_samples(source):
    """Use the panel's full date index to check each training and test date."""
    series = defaultdict(dict)
    signatures = {}
    origins = {}

    def add(row, sample):
        day, model = row["date"], row["model"]
        loss = Loss(int(row["n"]), float(row["sse"]), float(row["sae"]))
        require(
            loss.n > 0 and 0 <= loss.sse < float("inf") and 0 <= loss.sae < float("inf"),
            f"Invalid daily loss {sample} {model} {day}",
        )
        # For any finite error vector, ||e||₂ ≤ ||e||₁ ≤ √n ||e||₂.
        require(
            loss.sse * (1 - 1e-10) <= loss.sae**2 <= loss.n * loss.sse * (1 + 1e-10),
            f"Incompatible squared and absolute errors {sample} {model} {day}",
        )
        ids, target = row["ids_sha256"], row["target_sha256"]
        require(all(re.fullmatch("[0-9a-f]{64}", x) for x in (ids, target)), "Invalid hash")
        key = sample, day
        signature = loss.n, ids, target
        require(
            signatures.setdefault(key, signature) == signature,
            f"Unpaired observations {sample} {model} {day}",
        )
        data = series[sample, model]
        require(day not in data, f"Repeated row {sample} {model} {day}")
        data[day] = loss

    for branch in BRANCHES:
        path = source / "replication" / branch
        cfg = json.loads((path / "settings.json").read_text(encoding="utf8"))
        require(
            not cfg["pilot"] and cfg["steps"] == 1000 and cfg["seed"] == 42,
            f"Unexpected settings in {branch}",
        )
        for row in rows(path / "daily_sse.csv"):
            h, day = row["horizon"], row["date"]
            if branch.startswith("panel"):
                require(h == "panel" and row["control_date"] == day, f"Wrong control date {day}")
            else:
                require(h in {"0", "1", "5", "21"}, f"Unexpected horizon {h}")
                require(
                    origins.setdefault((h, day), row["origin"]) == row["origin"],
                    f"Training dates differ for {day} at h={h}",
                )
            add(row, h)

    dates = sorted(series["panel", "bs"])
    require(digest(dates) == CALENDAR_SHA256, "Different calendar of SPX sessions")
    require(
        sum(signatures["panel", d][0] for d in dates if d < CUT) == 604749,
        "Different size of the panel training sample",
    )
    test = [d for d in dates if d >= CUT]
    require(len(test) == 375, "Incorrect panel split")

    for h in ("0", "1", "5", "21"):
        for i in range(int(h), len(dates)):
            day = dates[i]
            require(origins.get((h, day)) == dates[i - int(h)], f"Shifted horizon {h} {day}")
            if h != "0":
                require(
                    signatures[h, day] == signatures["panel", day],
                    f"Panel and transferred surface differ on {day}",
                )

    for row in rows(source / "contribution" / "h5" / "daily.csv"):
        require(row["sample"] in {"all", "paired"}, "Invalid H5 sample")
        add(row, row["sample"])
    for day in test:
        # H5 uses training-only parity. Contract IDs agree but some target IVs change.
        require(
            signatures["all", day][:2] == signatures["0", day][:2],
            f"Different hidden strikes for H5 on {day}",
        )
        require(
            signatures["paired", day][0] <= signatures["all", day][0],
            f"Invalid size of H5 paired sample on {day}",
        )

    models = [
        m + s
        for m in ("bs", "ahbs", "cw", "heston")
        for s in ("", "_nn1", "_nn2", "_nn3", "_nn4", "_nn5")
    ]
    panel = [m + s for m in ("bs", "heston") for s in ("", "_nn3", "_nn3f")]
    expected = {(h, m) for h in ("0", "1", "5", "21") for m in models}
    expected.update(("panel", m) for m in panel)
    expected.update((s, m) for s in ("all", "paired") for m in H5_MODELS)
    require(set(series) == expected, "Missing or unexpected model series")
    for (sample, model), records in series.items():
        calendar = dates
        if sample in {"all", "paired"}:
            calendar = test
        elif sample.isdigit():
            calendar = dates[int(sample) :]
        require(sorted(records) == calendar, f"Calendar differs for {sample} {model}")
        if sample == "panel":
            # The six panel models report early dates too. Only test dates enter H4.
            records = {d: records[d] for d in test}
            series[sample, model] = records
        require(
            sum(v.n for v in records.values()) == COUNTS[sample],
            f"Incorrect number of contracts for {sample} {model}",
        )
    return series, dates
