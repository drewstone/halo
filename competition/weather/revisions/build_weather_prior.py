"""Rebuild the frozen weather-only dictionary from individually verified public NOAA AFD products."""

import argparse
import concurrent.futures
import csv
import datetime
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
IEM = "https://mesonet.agron.iastate.edu"
EXPECTED = "1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025"


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def split_bulk(blob):
    for item in blob.split(b"\x01\n")[1:]:
        if not item.endswith(b"\n\x03\n"):
            continue
        raw = item[:-3]
        # The two publisher serialization forms occasionally differ in their initial product counter.
        # Each candidate is usable only when both the frozen byte length and SHA-256 match.
        yield raw
        yield re.sub(rb"^([0-9]{3})\n\n", rb"\1 \n", raw, count=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bulk-cache", type=Path)
    args = parser.parse_args()
    manifest = HERE / "native/office-primer-sources.csv.gz"
    if sha256(manifest.read_bytes()) != "68c50e8c92dba99b9ebf91205ace68b58af59b07997436d5e37314b5561905f8":
        raise ValueError("Frozen source manifest changed")
    with gzip.open(manifest, "rt") as f:
        rows = list(csv.DictReader(f))
    wanted = {r["sha256"] for r in rows}
    found = {}
    if args.bulk_cache:
        for file in sorted(args.bulk_cache.iterdir()):
            if file.is_file() and file.suffix in (".txt", ".bulk", ".bin"):
                for raw in split_bulk(file.read_bytes()):
                    h = sha256(raw)
                    if h in wanted:
                        found[h] = raw

    def fetch_product(r):
        if r["sha256"] in found:
            return r["sha256"], found[r["sha256"]]
        try:
            raw = fetch(IEM + "/api/1/nwstext/" + urllib.parse.quote(r["product_id"]))
        except OSError:
            return r["sha256"], None
        return r["sha256"], raw if sha256(raw) == r["sha256"] else None

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        matches = list(pool.map(fetch_product, rows))
    found.update((h, raw) for h, raw in matches if raw is not None)
    missing = {r["product_id"][:6] + r["product_id"].split("-")[3] for r in rows if r["sha256"] not in found}

    def fetch_month(key):
        month = datetime.date(int(key[:4]), int(key[4:6]), 1)
        following = (month + datetime.timedelta(days=32)).replace(day=1)
        query = urllib.parse.urlencode(
            {"pil": key[6:], "sdate": f"{month}T00:00", "edate": f"{following}T00:00", "format": "TEXT", "limit": 5000}
        )
        return {
            h: raw
            for raw in split_bulk(fetch(IEM + "/cgi-bin/afos/retrieve.py?" + query))
            if (h := sha256(raw)) in wanted
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for data in pool.map(fetch_month, sorted(missing)):
            found.update(data)
    for row in rows:
        raw = found[row["sha256"]]
        if len(raw) != int(row["bytes"]) or sha256(raw) != row["sha256"]:
            raise ValueError("Public bulletin differs")
    data = b"".join(found[r["sha256"]] for r in rows)[:4194304]
    if len(data) != 4194304 or sha256(data) != EXPECTED:
        raise ValueError("Final weather prior differs")
    args.output.write_bytes(data)
    sys.stdout.write(
        json.dumps(
            {
                "manifest_sha256": sha256(manifest.read_bytes()),
                "verified_weather_products": len(rows),
                "bytes": len(data),
                "prior_sha256": sha256(data),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
