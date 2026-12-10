"""Replay the first update at one office using only its shipped receiver and wire stream."""

import argparse
import hashlib
import io
import json
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

U32 = struct.Struct(">I")
HEADER = struct.Struct(">3scIII")


def records(source):
    while prefix := source.read(4):
        if len(prefix) != 4:
            raise ValueError("Truncated length prefix")
        length = U32.unpack(prefix)[0]
        data = source.read(length)
        if len(data) != length:
            raise ValueError("Truncated record")
        yield prefix + data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def first_update(archive, wire, office, emit=None):
    selected = []
    with wire.open("rb") as stream:
        for record in records(stream):
            area, mode, _, _, original_length = HEADER.unpack_from(record, 4)
            if area.decode("ascii") == office:
                selected.append((record, mode.decode("ascii"), original_length))
                if len(selected) == 2:
                    break
    if len(selected) != 2 or selected[0][1] != "S" or selected[1][1] == "S":
        raise ValueError("This stream did not supply an initial bulletin and one update")
    received = b"".join(record for record, _, _ in selected)
    with tempfile.TemporaryDirectory() as td:
        installation = Path(td)
        instant = time.monotonic()
        with tarfile.open(archive) as bundle:
            bundle.extractall(installation, filter="data")
        unpack_seconds = time.monotonic() - instant
        started = time.monotonic()
        run = subprocess.run(
            ["/usr/bin/python3", "-IS", installation / "receiver.py"],
            input=received,
            capture_output=True,
            check=True,
            cwd=installation,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
        decode_seconds = time.monotonic() - started
    bulletin_data = list(records(io.BytesIO(run.stdout)))
    if len(bulletin_data) != len(selected):
        raise ValueError("Unexpected number of decoded bulletins")
    results = []
    for (wire_record, mode, expected_length), record in zip(selected, bulletin_data, strict=True):
        bulletin = record[4:]
        if len(bulletin) != expected_length:
            raise ValueError("Unexpected decoded bulletin length")
        results.append(
            {
                "mode": mode,
                "frame_bytes": len(wire_record),
                "wire_sha256": digest(wire_record),
                "original_bytes": len(bulletin),
                "restored_sha256": digest(bulletin),
            }
        )
    if emit:
        emit.write_bytes(bulletin_data[1][4:])
    return {
        "office": office,
        "receiver_bytes": archive.stat().st_size,
        "receiver_sha256": digest(archive.read_bytes()),
        "seed": results[0],
        "update": results[1],
        "received_bytes_including_seed_and_install": archive.stat().st_size + len(received),
        "unpack_seconds": unpack_seconds,
        "two_bulletin_decode_wall_seconds": decode_seconds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receiver", type=Path)
    parser.add_argument("wire", type=Path)
    parser.add_argument("--office", required=True)
    parser.add_argument("--emit", type=Path, help="Write the reconstructed update here")
    args = parser.parse_args()
    report = first_update(args.receiver, args.wire, args.office, args.emit)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
