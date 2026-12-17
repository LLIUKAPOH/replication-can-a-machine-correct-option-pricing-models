"""Join the three independently computed batches, then freeze the gate on 2016–17."""

import io
import json
from zipfile import ZipFile

import numpy as np

from replication.data import CUT

from . import gate
from .batch import SLOTS, dates_for, read_forecast, save_json, settings
from .daily import HERE, PRIVATE, ROOT, calendar, checksum, split
from .local import Query, design, visible_volumes

OUT = ROOT / "runs" / "contribution" / "h5"
FROZEN = OUT / "gate.json"


def archive_path(slot):
    return PRIVATE / f"slot{slot}.zip"


def manifest():
    return dict(
        archives={str(s): checksum(archive_path(s)) for s in SLOTS},
        sources={f: checksum(HERE / f) for f in ("local.py", "fit.py", "gate.py", "PROTOCOL.md")},
    )


def read_batches(days, early):
    """Read predictions only for the requested period, check the complete manifest."""
    expected = settings()
    records, details = {}, {}
    for slot in SLOTS:
        group = dates_for(days, slot)
        with ZipFile(archive_path(slot)) as z:
            meta = json.loads(z.read("settings.json"))
            wanted = dict(slot=slot, dates=[day.date for day in group], settings=expected)
            members = ["settings.json", *(day.date + ".npz" for day in group)]
            if meta != wanted or sorted(z.namelist()) != sorted(members):
                raise ValueError(f"Incompatible or incomplete slot {slot}")
            for day in group:
                if (day.date < CUT) != early:
                    continue
                if day.date in records:
                    raise ValueError(f"Repeated forecast {day.date}")
                data = io.BytesIO(z.read(day.date + ".npz"))
                records[day.date], details[day.date] = read_forecast(data, day)
    if sorted(records) != [d.date for d in days if (d.date < CUT) == early]:
        raise ValueError("Wrong calendar")
    return records, details


def cross_sections(days, early):
    records, details = read_batches(days, early)
    volumes = visible_volumes(days)
    for day in days:
        if (day.date < CUT) != early:
            continue
        visible, target = split(day)
        d = design(visible, volumes[day.date], Query.from_day(target), records[day.date])
        yield target, d, details[day.date]


def training_arrays(rows):
    x, nn, linear, y = [], [], [], []
    for target, d, _ in rows:
        if target.date >= CUT:
            raise ValueError("Evaluation date in the gating sample")
        x.append(d.x)
        nn.append(d.nn[d.covered])
        linear.append(d.local[d.covered])
        y.append(target.y[d.covered])
    return tuple(np.concatenate(a) for a in (x, nn, linear, y))


def load_gate():
    data = json.loads(FROZEN.read_text())
    if data["manifest"] != manifest() or data["settings"] != settings():
        raise ValueError("Training code, data or forecasts changed after freezing")
    g = data["model"]
    return gate.Gate(
        np.array(g["center"]), np.array(g["scale"]), np.array(g["theta"]), g["fixed"], g["fit_info"]
    )


def main():
    if FROZEN.exists():
        load_gate()
        print("Verified existing gate", checksum(FROZEN))
        return
    days = calendar()
    signature = manifest()
    x, nn, linear, y = training_arrays(cross_sections(days, early=True))
    if len(y) != 237188:
        raise ValueError("Unexpected paired training sample")
    print("Training on", len(y), "paired observations through", days[502].date, flush=True)
    model = gate.fit(x, nn, linear, y)
    if manifest() != signature:
        raise RuntimeError("Input changed during fitting")
    result = dict(
        manifest=signature,
        settings=settings(),
        model=model.state(),
        first=days[0].date,
        last=days[502].date,
        days=503,
        n_heldout=252750,
        n_paired=len(y),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(FROZEN, result)
    np.testing.assert_array_equal(model.weights(x), load_gate().weights(x))
    print("Fixed weight", model.fixed, "fit", model.fit_info)
    print("Frozen gate", checksum(FROZEN), flush=True)


if __name__ == "__main__":
    main()
