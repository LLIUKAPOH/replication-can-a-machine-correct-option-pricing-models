"""Fit and evaluate the H5 mixture on one machine, resuming compatible checkpoints."""

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Number of daily fits in parallel (default 2)",
    )
    args = parser.parse_args()

    # Set limits before loading NumPy. Children inherit the same environment.
    for name in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.umask(0o077)

    from . import batch, convergence, daily, evaluate, fit, verify

    if not daily.TENS.is_file():
        parser.error(
            "Missing panel_spx/options_train_parity.parquet. "
            "Run python -m data_tools.build --stage options first. See data/README.md"
        )
    days = daily.calendar()
    for slot in batch.SLOTS:
        batch.batch(slot, args.workers, days)
    del days
    for step in (fit, convergence, evaluate, verify):
        print(f"Running {step.__name__}", flush=True)
        step.main()
    print(
        "H5 complete. See runs/contribution/h5/primary.csv and runs/contribution/h5/verification.json."
    )


if __name__ == "__main__":
    main()
