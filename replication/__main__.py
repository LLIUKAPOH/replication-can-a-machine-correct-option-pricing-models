"""Run deliberately selected experiments. Importing this package starts no jobs."""

import argparse
import math
import os
from pathlib import Path

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ.setdefault(name, "1")

from . import heston, panel, report, surface
from .data import CONTROLS, OPTIONS, TENS, read_days
from .storage import begin, write_json


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage, models in (("surface", ["bs", "ahbs", "cw", "heston"]), ("panel", ["bs", "heston"])):
        sub = commands.add_parser(stage)
        sub.add_argument(
            "--models",
            choices=models,
            nargs="+",
            default=models[:2] if stage == "surface" else ["bs"],
        )
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--resume", action="store_true")
        sub.add_argument(
            "--pilot", type=int, default=0, help="N dates per split. Zero selects full data."
        )
        sub.add_argument("--profile", choices=["archive", "legacy"], default="archive")
        sub.add_argument("--scale", choices=["zscore", "minmax"], default="zscore")
        sub.add_argument("--steps", type=int, default=1000)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--inclusive", action="store_true")
        sub.add_argument(
            "--options",
            type=Path,
            default=OPTIONS,
            help="Alternative reviewed panel. Retains study calendar and key checks.",
        )
        sub.add_argument("--trace", action="store_true", help="Store the accepted SCG loss path")
        sub.add_argument("--nodes", type=int, default=heston.DEFAULT_NODES)
        sub.add_argument(
            "--width-scale",
            type=float,
            default=heston.DEFAULT_WIDTH,
            help="Multiplier for COS half-width",
        )
        sub.add_argument("--heston-start", choices=["default", "slow", "fast"], default="default")
        sub.add_argument("--max-nfev", type=int, default=100)
        if stage == "surface":
            sub.add_argument("--depths", type=int, choices=range(1, 6), nargs="+", default=[3])
            sub.add_argument("--split", choices=["both", "same", "future"], default="both")
            sub.add_argument("--workers", type=int, default=1)
            inner = sub.add_mutually_exclusive_group()
            inner.add_argument(
                "--inner", action="store_true", help="Internal 70/15/15 sensitivity only"
            )
            inner.add_argument(
                "--inner-control",
                action="store_true",
                help="Identical inner 70 percent training rows, no validation",
            )
            sub.add_argument(
                "--parity",
                choices=["standard", "tens", "common-standard", "common-tens"],
                default="standard",
                help="Alternative parity arms require --split same",
            )
            sub.add_argument("--carry", choices=["target", "origin"], default="target")
            sub.add_argument(
                "--spline", action="store_true", help="Add a descriptive cubic spline baseline"
            )
            sub.add_argument(
                "--figure1", action="store_true", help="Private prediction slice for 2018-09-17"
            )
        else:
            sub.add_argument("--extra", nargs="+", choices=list(panel.EXTRA), default=[])
            sub.add_argument("--controls", type=Path, default=CONTROLS)
            sub.add_argument("--importance", action="store_true")
            sub.add_argument(
                "--timing", choices=["current", "current-matched", "lagged"], default="current"
            )
    cfg = parser.parse_args()
    for values in [cfg.models, getattr(cfg, "depths", []), getattr(cfg, "extra", [])]:
        if len(set(values)) != len(values):
            parser.error("Remove duplicate model, depth or feature-set choices")
    if min(cfg.max_nfev, cfg.steps, getattr(cfg, "workers", 1)) < 1 or min(cfg.pilot, cfg.seed) < 0:
        parser.error("Positive budgets and worker count, nonnegative seed and pilot size required")
    if not 32 <= cfg.nodes <= 16384:
        parser.error("Choose 32 to 16384 COS modes")
    if not math.isfinite(cfg.width_scale) or cfg.width_scale <= 0:
        parser.error("A positive finite COS width multiplier is required")
    if cfg.stage == "surface":
        if cfg.parity != "standard" and cfg.split != "same":
            parser.error("Alternative parity designs are for --split same")
        if cfg.parity != "standard" and cfg.options.resolve() == TENS.resolve():
            parser.error("Choose a distinct original options file for the parity comparison")
        if cfg.figure1 and (cfg.split == "same" or cfg.pilot):
            parser.error("Figure 1 needs a full run with one-day transfer")
        if cfg.carry == "origin" and ("heston" not in cfg.models or cfg.split == "same"):
            parser.error("Origin carry is a time-transfer sensitivity for Heston")
    return cfg


def main():
    cfg = arguments()
    required = [cfg.options]
    if cfg.stage == "panel":
        required.append(cfg.controls)
    if getattr(cfg, "parity", "standard") != "standard":
        required.append(TENS)
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Missing {path}. See data/README.md for the input preparation steps.")
    days = read_days(cfg.inclusive, getattr(cfg, "parity", "standard"), cfg.options)
    out = begin(cfg)
    experiment = surface if cfg.stage == "surface" else panel
    paths = experiment.run(cfg, days, out)
    report.build(cfg, paths, out)
    if cfg.stage == "surface" and set(cfg.models).intersection({"cw", "heston"}):
        from .surface.diagnostics import export_calibrations

        export_calibrations(paths, out, cfg.max_nfev)
    write_json(out / "complete.json", dict(checkpoints=len(paths), pilot=bool(cfg.pilot)))


if __name__ == "__main__":
    main()
