"""Independent daily expert. Only visible quotes reach the optimiser."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import duckdb
import numpy as np

from replication import baselines, network
from replication.data import TENS, check_snapshot, read_days

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIVATE = ROOT / "runs" / "private" / "h5"
SAMPLE_HASH = "8b86a3132ed7429f7993291626a94a5f4f0cb80ee65e9181a1fd72dee5095fcf"


def checksum(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def sample_hash(panel):
    """Match the filtered contracts and raw quotes independently of Parquet encoding."""
    with duckdb.connect(config={"threads": 2}) as db:
        keys = db.execute(
            """
            select date - date '1970-01-01' as day_index, optionid,
                   exdate - date '1970-01-01' as expiry, am_settlement,
                   case cp_flag when 'C' then 1 when 'P' then -1 end as side,
                   strike, parity_strike, volume,
                   round(10000 * bid) as bid_units, round(10000 * ask) as ask_units
            from read_parquet(?) where mid > 0.125 order by date, optionid
        """,
            [str(panel)],
        ).fetchnumpy()
    digest = sha256()
    for column in keys.values():
        if np.ma.is_masked(column) or not np.isfinite(column).all():
            raise ValueError("Missing H5 contract or quote field")
        integers = column.astype("<i8", copy=False)
        if not np.array_equal(integers, column):
            raise ValueError("Unexpected fractional field in the H5 sample")
        digest.update(integers.tobytes())
    return digest.hexdigest()


def calendar():
    if not TENS.is_file():
        raise FileNotFoundError(
            "Build panel_spx/options_train_parity.parquet first. See data/README.md"
        )
    if sample_hash(TENS) != SAMPLE_HASH:
        raise ValueError(
            "Different H5 contracts, raw prices, volumes or parity strikes. "
            "Check the WRDS vintage and the filters in data/README.md"
        )
    days = read_days(inclusive=False, parity="tens")
    check_snapshot(days, False)
    if any(np.any(day.strike % 5 != 0) for day in days):
        raise ValueError("Expected the SPX five-point grid")
    if sum(np.count_nonzero(day.strike % 10) for day in days[:503]) != 252750:
        raise ValueError("Unexpected number of early hidden quotes")
    if sum(np.count_nonzero(day.strike % 10) for day in days[503:]) != 270920:
        raise ValueError("Unexpected number of late hidden quotes")
    return days


@dataclass(frozen=True)
class Spec:
    seed: int = 42
    steps: int = 1000
    profile: str = "archive"
    scale: str = "zscore"
    depth: int = 3


def split(day):
    visible = day.strike % 10 == 0
    if not visible.any() or visible.all():
        raise ValueError(f"Degenerate split on {day.date}")
    return day.subset(visible), day.subset(~visible)


def predict(visible, x_query, spec=Spec()):
    """Same initialization, AHBS basis, scaling and SCG as the replication."""
    if np.any(visible.strike % 10 != 0):
        raise ValueError("Hidden strike in the visible cross-section")
    seed = spec.seed + int(visible.date.replace("-", ""))
    baseline, parameters = baselines.daily("ahbs", visible, spec)
    net = network.fit(visible.x, visible.y - baseline(visible), spec.depth, spec, seed)
    # AHBS only needs the coordinates. A query carries no prices, IV or volume.
    surface = baselines.quadratic(x_query) @ np.asarray(parameters["beta"])
    forecast = surface + net(x_query)
    if not np.isfinite(forecast).all():
        raise ArithmeticError(f"Nonfinite daily expert on {visible.date}")
    return forecast, net.info
