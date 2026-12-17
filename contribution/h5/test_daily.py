"""Integration checks on the estimation window, with no access to test scores."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np

from replication import surface

from . import batch, daily


class SampleFingerprint(unittest.TestCase):
    def test_encoding_and_hidden_quote_parity(self):
        # Reordering and compression must not change the fingerprint.
        # Selecting a hidden strike in the parity pair must change it.
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("a.parquet", "b.parquet", "c.parquet")]
            with duckdb.connect() as db:
                db.execute("""
                    create table quotes as
                    select date '2018-01-02' as date, k as optionid,
                           date '2018-03-16' as exdate, 0 as am_settlement,
                           'C' as cp_flag, k as strike, 100 as parity_strike,
                           25 as volume, 1.0 as bid, 1.2 as ask, 1.1 as mid
                    from (values (100), (105), (110)) s(k)
                """)
                db.execute("copy quotes to ? (format parquet)", [str(paths[0])])
                db.execute(
                    "copy (select * from quotes order by optionid desc) to ? "
                    "(format parquet, compression zstd)",
                    [str(paths[1])],
                )
                db.execute("update quotes set parity_strike=105")
                db.execute("copy quotes to ? (format parquet)", [str(paths[2])])
            self.assertEqual(daily.sample_hash(paths[0]), daily.sample_hash(paths[1]))
            self.assertNotEqual(daily.sample_hash(paths[0]), daily.sample_hash(paths[2]))


@unittest.skipUnless(daily.TENS.is_file(), "H5 integration tests require the private panel")
class Daily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.days = daily.calendar()

    def test_calendar(self):
        dates = [d.date for slot in batch.SLOTS for d in batch.dates_for(self.days, slot)]
        self.assertEqual(sorted(dates), [d.date for d in self.days])
        self.assertEqual(len(set(dates)), 878)
        self.assertEqual([len(batch.dates_for(self.days, j)) for j in batch.SLOTS], [293, 293, 292])

    def test_replication(self):
        train, hidden = daily.split(self.days[0])
        spec = daily.Spec(steps=50)
        cfg = SimpleNamespace(
            **vars(spec),
            inner=False,
            inner_control=False,
            spline=False,
            models=("ahbs",),
            depths=(3,),
        )
        rows, diag = surface.fit_split(train, [(0, hidden)], cfg)
        pred, info = daily.predict(train, hidden.x, spec)
        self.assertEqual(info["parameter_sha256"], diag["ahbs_nn3"]["parameter_sha256"])
        self.assertAlmostEqual(
            float((pred - hidden.y) @ (pred - hidden.y)),
            rows[0]["predictions"]["ahbs_nn3"]["sse"],
            places=9,
        )
        with self.assertRaises(ValueError):
            daily.predict(hidden, train.x, spec)

    def test_checkpoint(self):
        day = self.days[0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            batch.forecast_job((day, folder))
            path = batch.path_for(folder, day)
            nn, details = batch.read_forecast(path, day)
            self.assertTrue(np.isfinite(nn).all())
            self.assertGreater(details["accepted"], 0)
            with self.assertRaises(ValueError):
                batch.read_forecast(path, self.days[1])


if __name__ == "__main__":
    unittest.main()
