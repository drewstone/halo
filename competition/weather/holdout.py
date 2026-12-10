"""Rebuild the blind AFD panel from the Iowa Environmental Mesonet AFOS archive."""

import argparse
import gzip
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DAYS = ("20261203", "20261204", "20261205")
START, END = "2026-12-03T00:00Z", "2026-12-06T00:00Z"
ENDPOINT = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
EMPTY = {
    b"no results",
    b"no results found",
    b"no results found.",
    b"no products found",
    b"no results found for your query.",
}
MEMBER = re.compile(r"([A-Z0-9]+)_(\d{12})([^/]*)\.txt")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode_line(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii") + b"\n"


def read_office(office, cache):
    product = f"AFD{office}"
    url = (
        ENDPOINT
        + "?"
        + urllib.parse.urlencode({"pil": product, "sdate": START, "edate": END, "fmt": "zip", "limit": 9999})
    )
    path = cache / f"{office}.zip"
    if path.exists():
        data = path.read_bytes()
    else:
        for attempt in range(4):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "AFD-research/1.0"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    data = response.read()
                if not zipfile.is_zipfile(io.BytesIO(data)) and data.strip().lower() not in EMPTY:
                    raise ValueError(f"Unexpected AFOS response for {office}")
                path.with_suffix(".tmp").write_bytes(data)
                path.with_suffix(".tmp").replace(path)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    items = []
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if len(archive.infolist()) >= 9999:
                raise ValueError(f"AFOS archive reached its request limit for {office}")
            for info in archive.infolist():
                match = MEMBER.fullmatch(info.filename)
                if not match or match[1] != product:
                    raise ValueError(f"Unexpected AFOS member {info.filename} for {product}")
                if match[2][:8] not in DAYS:
                    continue
                raw = archive.read(info)
                if not raw:
                    raise ValueError(f"Empty AFOS member {info.filename}")
                items.append((match[2], product, digest(raw), info.filename, raw))
    elif data.strip().lower() not in EMPTY:
        raise ValueError(f"Corrupt cached response for {office}")
    return {"office": office, "url": url, "archive_sha256": digest(data), "eligible": len(items)}, items


def build(target):
    target = target.resolve()
    if target.is_relative_to(HERE.parents[1]):
        raise ValueError("Choose an output directory outside the repository")
    cache, messages = target / "archives", target / "messages"
    cache.mkdir(parents=True, exist_ok=True)
    messages.mkdir(exist_ok=True)
    offices = (HERE / "offices.txt").read_text().splitlines()
    if len(offices) != 60 or len(set(offices)) != 60:
        raise ValueError("Expected the registered 60 offices")
    with ThreadPoolExecutor(max_workers=3) as pool:
        fetched = list(pool.map(lambda office: read_office(office, cache), offices))
    seen, office_days = set(), set()
    manifest, direct = [], []
    for minute, product, checksum, member, raw in sorted(item for _, items in fetched for item in items):
        if checksum in seen:
            continue
        seen.add(checksum)
        office = product[3:]
        name = f"{minute}-{product}-{checksum[:16]}.txt"
        (messages / name).write_bytes(raw)
        row = {
            "id": f"{minute}-IEM-AFOS-{product}-{checksum[:16]}",
            "group": office,
            "path": f"messages/{name}",
            "member": member,
            "sha256": checksum,
            "bytes": len(raw),
        }
        manifest.append(row)
        office_day = office, minute[:8]
        if office_day not in office_days:
            office_days.add(office_day)
            direct.append(
                {
                    "id": row["id"],
                    "group": office,
                    "sha256": checksum,
                    "bytes": len(raw),
                    "text": raw.decode("utf-8", errors="strict"),
                }
            )
    if not manifest:
        raise ValueError("No eligible forecasts found; keep the empty archive receipts and investigate coverage")
    (target / "manifest.jsonl").write_bytes(b"".join(map(encode_line, manifest)))
    with (
        (target / "direct.jsonl.gz").open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped,
    ):
        zipped.writelines(map(encode_line, direct))
    summary = {
        "interval_utc": [START, END],
        "offices_registered": len(offices),
        "offices_observed": len({x["group"] for x in manifest}),
        "messages": len(manifest),
        "total_bytes": sum(x["bytes"] for x in manifest),
        "direct_messages": len(direct),
        "direct_bytes": sum(x["bytes"] for x in direct),
        "exact_duplicate_issuances_skipped": sum(len(items) for _, items in fetched) - len(seen),
        "missing_office_days": sorted(
            [office, day] for office in offices for day in DAYS if (office, day) not in office_days
        ),
        "manifest_sha256": digest((target / "manifest.jsonl").read_bytes()),
        "direct_gzip_sha256": digest((target / "direct.jsonl.gz").read_bytes()),
        "sources": [source for source, _ in fetched],
    }
    (target / "sources.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "sources"}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
