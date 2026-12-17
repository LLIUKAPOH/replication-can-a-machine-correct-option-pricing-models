"""Entry point. No argument means offline verification of the supplied results."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REP = RUNS / "replication"
INPUTS = ROOT / "panel_spx"
STAGES = (
    "verify",
    "pilot",
    "surface",
    "panel",
    "joint",
    "h5",
    "parity",
    "persistence",
    "vix",
    "all",
)


def launch(module, *args):
    command = [sys.executable, "-B", "-m", module, *map(str, args)]
    print("+ python", *command[2:], flush=True)
    proc = subprocess.run(command, cwd=ROOT)
    if proc.returncode:
        raise SystemExit(proc.returncode)


def check_inputs(stage):
    required = set()
    if stage in ("pilot", "surface", "panel", "persistence", "vix", "all"):
        required.add("options.parquet")
    if stage in ("panel", "vix", "all"):
        required.add("daily_extended.parquet")
    if stage in ("h5", "parity", "all"):
        required.add("options_train_parity.parquet")
    missing = sorted(name for name in required if not (INPUTS / name).is_file())
    if missing:
        raise SystemExit(
            "Missing files in panel_spx/ — "
            + ", ".join(missing)
            + ". See data/README.md. Run python reproduce.py to verify results without WRDS."
        )


def estimate(folder, *spec):
    # Replication checks the source, parameters, inputs and library versions
    # before reusing even a single checkpoint. Never write into results/.
    flags = ["--resume"] if (folder / "settings.json").is_file() else []
    launch("replication", *spec, "--output", folder, *flags)


def join():
    from replication.joint import combine

    names = ["depth", "panel_bs", "panel_heston"]
    missing = [name for name in names if not (REP / name / "complete.json").is_file()]
    if missing:
        raise SystemExit("Complete the following runs in runs/replication/ first — " + ", ".join(missing))
    from tempfile import TemporaryDirectory

    dest = RUNS / "inference"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RUNS) as tmp:
        output = Path(tmp) / "combined"
        combine([REP / name for name in names], output)
        if json.loads((output / "inputs.json").read_text())["missing"]:
            raise ValueError("Incomplete H1–H4 comparisons")
        for name in ("hypotheses_joint.csv", "inputs.json"):
            (output / name).replace(dest / name)
    print("H1–H4 → runs/inference/hypotheses_joint.csv")


def persistence(workers):
    for variant, options in (
        ("strict_42", []),
        ("strict_123", ["--seed", "123"]),
        ("inclusive_42", ["--inclusive"]),
    ):
        dest = RUNS / "contribution" / "persistence" / variant
        if (dest / "summary.json").exists():
            print("Keeping the completed supplementary run in", dest)
            continue
        launch("contribution.persistence.fit", "--workers", workers, "--output", dest, *options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=STAGES, default="verify")
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Parallel daily fits. The full panel fits run sequentially.",
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"
    stage, workers = args.stage, args.workers
    if stage == "verify":
        launch("verification")
        launch("contribution.parity")
        launch("verification.extra")
        return

    check_inputs(stage)
    if stage == "pilot":
        estimate(
            RUNS / "pilot",
            "surface",
            "--pilot",
            3,
            "--steps",
            10,
            "--workers",
            workers,
            "--models",
            "bs",
            "ahbs",
        )
        print("Pilot complete. See runs/pilot/metrics.csv")
        return
    if stage in ("surface", "all"):
        for name, models in (("depth", ("bs", "ahbs")), ("structural_depth", ("cw", "heston"))):
            estimate(
                REP / name,
                "surface",
                "--models",
                *models,
                "--depths",
                1,
                2,
                3,
                4,
                5,
                "--workers",
                workers,
            )
    if stage in ("panel", "all"):
        for model in ("bs", "heston"):
            estimate(REP / f"panel_{model}", "panel", "--models", model, "--importance")
    if stage in ("joint", "all"):
        join()
    if stage in ("h5", "all"):
        launch("contribution.h5", "--workers", workers)
    if stage in ("parity", "all"):
        if (
            not (REP / "depth/daily_sse.csv").exists()
            or not (RUNS / "private/h5/slot5.zip").exists()
        ):
            raise SystemExit(
                "Run python reproduce.py surface and python reproduce.py h5 first."
            )
        launch("contribution.parity", "--rebuild")
    if stage in ("persistence", "all"):
        persistence(workers)
        from verification.extra import check_persistence

        folder = RUNS / "contribution/persistence"
        check_persistence(folder, folder / "robustness.csv")
    if stage in ("vix", "all"):
        estimate(
            RUNS / "contribution/vix_pilot",
            "panel",
            "--models",
            "bs",
            "--pilot",
            33,
            "--extra",
            "vix",
            "reduced",
            "no_vix",
            "--importance",
            "--nodes",
            256,
            "--width-scale",
            1,
        )
    if stage == "all":
        launch("verification", "--source", "runs", "--output", "runs/verified_refit")


if __name__ == "__main__":
    main()
