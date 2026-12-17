"""Construct the option panels and daily controls from local source files.

Run from the repository root with python -m data_tools.build --stage all.
Existing Parquet files are reused. No data are downloaded by this command.
"""

import argparse
import csv
import gzip
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from . import audit, build_base_daily, build_daily, prepare_options, short_quotes

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
SOURCES = ROOT / "data/sources"
PANEL = ROOT / "panel_spx"
OPTIONS = PANEL / "options.parquet"
TRAIN = PANEL / "options_train_parity.parquet"
BASE = PANEL / "daily.parquet"
CONTROLS = PANEL / "daily_extended.parquet"
OXFORD = PANEL / "rv5_oxford.parquet"
QUOTES = RAW / "quotes.gz"
INDEX = RAW / "index.gz"
BILLS = RAW / "DTB3.csv"
FRED = ("VIXCLS", "USEPUINDXD", "DGS10", "DGS3MO", "DBAA")
QUOTE_COLS = (
    "secid",
    "date",
    "optionid",
    "exdate",
    "cp_flag",
    "am_settlement",
    "strike_price",
    "best_bid",
    "best_offer",
    "volume",
    "exercise_style",
    "impl_volatility",
)


def check_inputs(make_panels, make_controls):
    """Check inputs for unfinished work, without opening a writable database."""
    required = {}
    if make_panels or make_controls:
        required[QUOTES] = QUOTE_COLS
    if make_panels:
        required[INDEX] = ("secid", "date", "close")
    if make_panels or (make_controls and not BASE.exists()):
        required[BILLS] = ("observation_date", "DTB3")
    if make_controls:
        if not make_panels:
            required[OPTIONS] = ()
        if not BASE.exists():
            for name in FRED:
                required[SOURCES / f"{name}.csv"] = ("observation_date", name)
            required[SOURCES / "ADS.csv"] = ("date", "ads_revised")
            required[SOURCES / "LTV.csv"] = ("DATE", "CLOSE")
        required[SOURCES / "SPOTVOL.csv"] = ("DATE", "CLOSE")
        required[SOURCES / "spy.zip"] = ()
        if not OXFORD.exists():
            required[SOURCES / "rv5.rda"] = ()

    errors = []
    for path, columns in required.items():
        name = path.relative_to(ROOT)
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"{name} — file missing or empty")
            continue
        if columns:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
                header = f.readline()
                fields = next(csv.reader([header]))
            missing = sorted(set(columns) - set(fields))
            if missing:
                errors.append(f"{name} — missing columns {', '.join(missing)}")
            if path == QUOTES and not header.startswith("secid,date,"):
                errors.append(f"{name} — the header must start with unquoted secid,date")
        elif path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                if "1_min_SPY_2008-2021.csv" not in archive.namelist():
                    errors.append(f"{name} — expected 1_min_SPY_2008-2021.csv at the root of the archive")
    if make_controls and not OXFORD.exists() and not shutil.which("Rscript"):
        errors.append("Reading rv5.rda requires Rscript from a base R installation.")
    if errors:
        raise ValueError("Check the input files against data/README.md\n  " + "\n  ".join(errors))


def build_options(missing):
    """Stream the full WRDS archive once and use the same rows for both designs."""
    with TemporaryDirectory(dir=PANEL) as tmp:
        study = Path(tmp) / "study.csv"
        prepare_options.select_period(QUOTES, study)
        for dest in missing:
            work = Path(tmp) / dest.stem
            work.mkdir()
            args = argparse.Namespace(
                quotes=QUOTES,
                index=INDEX,
                rates=BILLS,
                parity_tens=dest == TRAIN,
                fallback_q=None,
                out=work / dest.name,
            )
            prepare_options.assemble(args, work, study=study)
            args.out.with_suffix(".parity.json").replace(dest.with_suffix(".parity.json"))
            args.out.replace(dest)


def build_controls():
    if not BASE.exists():
        build_base_daily.build(SOURCES, OPTIONS, BASE, rates=BILLS)
    with TemporaryDirectory(dir=PANEL) as tmp:
        short = Path(tmp) / "short.csv"
        short_quotes.extract(QUOTES, short)
        build_daily.build(SOURCES, short, Path(tmp), BASE, CONTROLS)


def check_training_parity():
    """Audit hidden-strike exclusion without requiring a byte-identical Parquet."""
    with duckdb.connect() as db:
        observed = db.execute(
            """
            select count(*), count(distinct date), count(distinct (date,optionid)),
                   countif(mid>0.125), countif(mid>0.125 and strike%10<>0),
                   countif(parity_strike is null or parity_strike%10<>0)
            from read_parquet(?)
        """,
            [str(TRAIN)],
        ).fetchone()
    if observed != (1271354, 878, 1271354, 1267194, 523670, 0):
        raise ValueError(f"Unexpected sample or hidden parity legs in {TRAIN.name} — {observed}")
    print("Train-only parity:", observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("options", "controls", "all"), default="all")
    parser.add_argument("--check", action="store_true", help="Only check files and columns")
    args = parser.parse_args()
    if args.stage == "controls" and not OPTIONS.is_file():
        parser.error("Run python -m data_tools.build --stage options first.")
    missing = [p for p in (OPTIONS, TRAIN) if not p.is_file() and args.stage != "controls"]
    controls = args.stage != "options" and not CONTROLS.is_file()
    try:
        check_inputs(missing, controls)
    except (ValueError, OSError, zipfile.BadZipFile, csv.Error) as error:
        parser.error(str(error))
    for path in missing + ([CONTROLS] if controls else []):
        print("Pending build —", path.name)
    if args.check:
        print("Checked the inputs for missing panels. No panels were built.")
        return
    PANEL.mkdir(exist_ok=True)
    if missing:
        build_options(missing)
    if controls:
        build_controls()
    if args.stage != "controls":
        check_training_parity()
    audit.audit()
    print("Done. See panel_spx/ for the panels and runs/data_audit/ for the audit.")


if __name__ == "__main__":
    main()
