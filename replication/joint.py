"""Recompute Holm adjustments from completed, compatible primary runs without refitting."""

import argparse
import csv
from pathlib import Path

from .inference import PRIMARY, adjust
from .report import table
from .storage import read_json, write_json


def combine(folders, out):
    seen, stage_inputs, shared = {}, {}, {}
    supplied = {}
    for folder in folders:
        cfg = read_json(folder / "settings.json")
        coverage = read_json(folder / "coverage.json")
        if read_json(folder / "complete.json")["pilot"] or not coverage["default_design"]:
            raise ValueError("Use only finished full primary specifications")
        stage = cfg["stage"]
        fingerprint = (cfg["sha256"], cfg["python"], cfg["packages"])
        if stage_inputs.setdefault(stage, fingerprint) != fingerprint:
            raise ValueError("Incompatible code, inputs or versions within family")
        for name, digest in cfg["sha256"].items():
            if shared.setdefault(name, digest) != digest:
                raise ValueError(f"Different source or input {name}")
        expected = {name: (a, b) for name, a, b in PRIMARY[stage]}
        with (folder / "hypotheses.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                if row["primary"] != "True" or row["lag"] != "5":
                    continue
                name = row["hypothesis"]
                if name in seen:
                    raise ValueError(f"Repeated {name}. Choose one run per planned comparison")
                if row["family"] != stage or expected.get(name) != (
                    row["baseline"],
                    row["alternative"],
                ):
                    raise ValueError(f"Unexpected test {name}")
                if row["status"] != "ok":
                    raise ValueError(f"Resolve the degenerate test {name} before combining")
                row["p"] = float(row["p"])
                seen[name] = row
                supplied[name] = folder.name
    if not seen:
        raise ValueError("No primary tests supplied")
    for family, specs in PRIMARY.items():
        batch = [r for r in seen.values() if r["family"] == family]
        adjust(batch, len(specs))
        for row in batch:
            row["family_complete"] = len(batch) == len(specs)
            row["alternative_better_5pct"] = bool(
                row["reject_5pct"] and float(row["delta_mse"]) > 0
            )
    combined = [dict(hypothesis=k, p=v["p"]) for k, v in seen.items()]
    size = sum(map(len, PRIMARY.values()))
    adjust(combined, size)
    for item in combined:
        row = seen[item["hypothesis"]]
        row.update(
            holm_all_six_p=item["holm_p"],
            all_six_complete=len(seen) == size,
            alternative_better_all_six=bool(item["reject_5pct"] and float(row["delta_mse"]) > 0),
        )
    out.mkdir(exist_ok=False, parents=True)
    table(out / "hypotheses_joint.csv", list(seen.values()))
    write_json(
        out / "inputs.json",
        dict(
            runs=supplied,
            sha256=shared,
            missing=[h for tests in PRIMARY.values() for h, _, _ in tests if h not in seen],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.runs, args.output)
