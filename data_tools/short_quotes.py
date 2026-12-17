"""Extract only the short-dated SPX quotes required for the auxiliary measures."""

import argparse
import csv
import gzip
from datetime import date
from pathlib import Path


def extract(source, output):
    first = b"2016-01-04"
    last = b"2019-06-28"
    with gzip.open(source, "rb") as archive, output.open("w", newline="") as out:
        fields = next(archive).decode("utf-8-sig").strip().split(",")
        columns = [
            "secid",
            "date",
            "exdate",
            "am_settlement",
            "cp_flag",
            "strike_price",
            "best_bid",
            "best_offer",
            "impl_volatility",
        ]
        idx = [fields.index(c) for c in columns]
        if idx[:2] != [0, 1]:
            raise ValueError("Expected WRDS CSV beginning with secid,date in ISO format")
        writer = csv.writer(out)
        writer.writerow(["date", "exdate", "dte", "am", "side", "strike", "bid", "ask", "iv"])
        missing = (b"", b".", b"NA", b"N/A")
        previous_pair = None
        for line in archive:
            if not line.startswith(b"108105,") or not first <= line[7:17] <= last:
                continue
            # The selected columns in this WRDS export all precede the issuer name.
            row = line.split(b",", max(idx) + 1)
            if b'"' in b"".join(row[:-1]):
                row = [s.encode() for s in next(csv.reader([line.decode()]))]
            _, day, expiry, am, side, strike, bid, ask, iv = (row[j].strip() for j in idx)
            if bid in missing or ask in missing:
                continue
            if iv in missing:
                iv = b""
            pair = (day, expiry)
            if pair != previous_pair:
                day_text = day.decode()
                ex_text = expiry.decode()
                days = (date.fromisoformat(ex_text) - date.fromisoformat(day_text)).days
                previous_pair = pair
            dte = days - int(am)
            if 2 <= dte <= 16 and bid and ask and float(ask) >= float(bid) >= 0:
                writer.writerow(
                    [
                        day_text,
                        ex_text,
                        dte,
                        int(am),
                        side.decode(),
                        int(strike) / 1000,
                        float(bid),
                        float(ask),
                        iv.decode(),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrds", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.wrds, args.output)
