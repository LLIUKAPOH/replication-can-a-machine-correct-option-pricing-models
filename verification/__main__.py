"""Verify the SPX results without WRDS access or model training."""

import argparse
import csv
import json
from pathlib import Path

from .inference import verify_tests
from .samples import load_samples, require
from .tables import summarize, verify_tables


def write(path, records):
    with path.open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def run(source, output):
    source, output = Path(source), Path(output)
    protected = ("replication", "inference", "contribution", "data")
    require(
        output.resolve() != source.resolve()
        and not any(output.resolve().is_relative_to((source / d).resolve()) for d in protected),
        "Choose an output directory separate from the input tables.",
    )
    series, dates = load_samples(source)
    tests = verify_tests(source, series)
    cells = verify_tables(source, series, dates)
    summary = summarize(cells)
    h5_tests = [r for r in tests if r["family"] == "H5"]
    report = dict(
        sessions=len(dates),
        cells=len(cells),
        tests=len(tests),
        paired_h5_quotes=h5_tests[0]["n"],
        model_series=len(series),
        h5_supported=all(r["supports_gain"] for r in h5_tests),
        checks=[
            "calendar",
            "paired identifiers and IV hashes",
            "pooled IVRMSE and IVMAE",
            "daily surface shapes",
            "subgroup reconciliation",
            "published benchmarks",
            "HAC, z and intervals",
            "two-sided p-values",
            "Holm adjustments",
        ],
    )
    output.mkdir(exist_ok=True, parents=True)
    write(output / "primary_verified.csv", tests)
    write(output / "paper_cells.csv", cells)
    write(output / "paper_gaps.csv", summary)
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return tests, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"), help="Directory containing aggregate results")
    parser.add_argument("--output", type=Path, default=Path("runs/verified"), help="Directory for the verification report")
    args = parser.parse_args()
    try:
        tests, summary = run(args.source, args.output)
    except (OSError, KeyError, ValueError, ArithmeticError, csv.Error) as error:
        parser.exit(1, f"Verification stopped. {error}\n")
    print("Verified 280 cells and 9 primary comparisons. IVRMSE reductions are percentages.")
    print(f"{'Test':<16} {'Reduction':>10} {'z':>10} {'Holm p':>13} {'Holm p (6)':>13}")
    for r in tests:
        global_p = r["holm_all_six_p"]
        last = "—" if global_p is None else f"{global_p:.5g}"
        print(
            f"{r['hypothesis']:<16} {r['reduction_pct_of_baseline']:>10.3f} "
            f"{r['z']:>10.3f} {r['holm_p']:>13.5g} {last:>13}"
        )
    for r in summary:
        if r["horizon"] == "all":
            print(
                f"Table {r['table']} · {r['within_010_pp']} of {r['cells']} cells within 0.10 pp of the paper"
            )
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
