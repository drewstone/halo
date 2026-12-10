"""Build Hub tables from a frozen NWS holdout created by holdout.py and verify every release byte."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = pa.schema(
    [
        ("id", pa.string()),
        ("office", pa.string()),
        ("bytes", pa.int64()),
        ("sha256", pa.string()),
        ("raw", pa.binary()),
        ("source_url", pa.string()),
    ]
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    src, dest = args.corpus.resolve(), args.dataset.resolve()
    summary = json.loads((src / "sources.json").read_bytes())
    records = (src / "manifest.jsonl").read_bytes()
    primary_gzip = (src / "direct.jsonl.gz").read_bytes()
    if (
        sha(records) != summary["manifest_sha256"]
        or sha(primary_gzip) != summary["direct_gzip_sha256"]
    ):
        raise ValueError(
            "The registered holdout source files differ from their signed-off digests"
        )
    sources = {row["office"]: row["url"] for row in summary["sources"]}
    direct = {
        row["id"]: row
        for row in map(json.loads, gzip.decompress(primary_gzip).splitlines())
    }
    if (
        len(sources) != summary["offices_registered"]
        or len(direct) != summary["direct_messages"]
    ):
        raise ValueError("Holdout source inventory does not reconcile")
    ordered, daily, unique, groups = [], [], set(), set()
    allowed = {"20261203", "20261204", "20261205"}
    for line in records.splitlines():
        row = json.loads(line)
        ident, office, digest = row["id"], row["group"], row["sha256"]
        raw = (src / row["path"]).read_bytes()
        if (
            not bytes(raw).strip()
            or sha(raw) != digest
            or len(raw) != row["bytes"]
            or digest in unique
        ):
            raise ValueError(f"Unexpected bytes or duplicate {ident}")
        if (
            ident[:8] not in allowed
            or office not in sources
            or "-AFD" + office + "-" not in ident
        ):
            raise ValueError(f"Invalid office/date {ident}")
        if b"copyright" in raw.lower() or b"all rights reserved" in raw.lower():
            raise ValueError(
                f"Review the source rights marking on {ident} before packaging it"
            )
        unique.add(digest)
        item = {
            "id": ident,
            "office": office,
            "bytes": len(raw),
            "sha256": digest,
            "raw": raw,
            "source_url": sources[office],
        }
        ordered.append(item)
        key = (office, ident[:8])
        if key not in groups:
            groups.add(key)
            if ident not in direct or raw != direct[ident]["text"].encode("utf-8"):
                raise ValueError(
                    f"Primary selection differs from earliest eligible bulletin for {key}"
                )
            daily.append(item)
    if (
        len(ordered) != summary["messages"]
        or len(daily) != len(direct)
        or sum(x["bytes"] for x in ordered) != summary["total_bytes"]
    ):
        raise ValueError(
            "Recovered rows disagree with the registered dataset inventory"
        )
    paths = {
        kind: dest / "data" / f"december_{kind}.parquet"
        for kind in ("primary", "revisions")
    }
    for kind, rows in [("primary", daily), ("revisions", ordered)]:
        target = paths[kind]
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pylist(rows, schema=COLUMNS),
            target,
            compression="zstd",
            compression_level=6,
        )
        check = pq.read_table(target).to_pylist()
        if any(x != y for x, y in zip(rows, check, strict=True)):
            raise ValueError(f"Parquet projection changed a {kind} row")
    (dest / "sources").mkdir(exist_ok=True)
    for f, name in [
        ("sources.json", "december-source-receipts.json"),
        ("manifest.jsonl", "december-issuances.jsonl"),
    ]:
        shutil.copyfile(src / f, dest / "sources" / name)
    (dest / "judge").mkdir(exist_ok=True)
    (dest / "judge/december-primary.jsonl.gz").write_bytes(primary_gzip)
    stats = {k: v for k, v in summary.items() if k != "sources"}
    stats["tables"] = {k: sha(v.read_bytes()) for k, v in paths.items()}
    (dest / "sources/december-packaging.json").write_text(
        json.dumps(stats, indent=2) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
