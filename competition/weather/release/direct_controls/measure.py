"""Measure independent lossless conventional forecast frames, including the actual sizes of delivered decoders."""

import argparse
import gzip
import hashlib
import io
import json
import lzma
import platform
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = "1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025"
U32 = struct.Struct(">I")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, **kwargs).stdout


def frame(raw):
    return U32.pack(len(raw)) + raw


def packets(stream):
    data = io.BytesIO(stream)
    while length := data.read(4):
        if len(length) != 4:
            raise ValueError("Truncated packet length")
        size = U32.unpack(length)[0]
        content = data.read(size)
        if len(content) != size:
            raise ValueError("Truncated packet body")
        yield length + content


def package(path, files):
    with tarfile.open(path, "w:xz", format=tarfile.USTAR_FORMAT, preset=9) as dest:
        for name, (body, mode) in sorted(files.items()):
            part = tarfile.TarInfo(name)
            part.mtime, part.size, part.mode = 0, len(body), mode
            dest.addfile(part, io.BytesIO(body))
    return {
        "bytes": path.stat().st_size,
        "sha256": sha(path.read_bytes()),
        "members": sorted(files),
    }


def check_results(method, samples, frames, decoded, pkg, output, elapsed):
    if len(samples) != len(frames) or len(samples) != len(decoded):
        raise ValueError(f"{method}: count mismatch")
    rows = []
    for record, wire, restored in zip(samples, frames, decoded, strict=True):
        ident, office, raw, expected = record
        if restored != raw or sha(restored) != expected:
            raise ValueError(f"{method}: decoded bytes differ for {ident}")
        rows.append(
            {
                "id": ident,
                "office": office,
                "raw_bytes": len(raw),
                "sha256": expected,
                "frame_bytes": len(wire),
                "frame_sha256": sha(wire),
                "restored_sha256": sha(restored),
            }
        )
    # The retained wire file stores each native frame consecutively. The accompanying
    # per-message receipt gives explicit cut points for independently delivered files.
    (output / f"{method}.frames").write_bytes(b"".join(frames))
    (output / f"{method}.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
    )
    nbytes = sum(r["frame_bytes"] for r in rows)
    return {
        "method": method,
        "messages": len(rows),
        "raw_bytes": sum(r["raw_bytes"] for r in rows),
        "frame_bytes": nbytes,
        "receiver_bytes": pkg["bytes"],
        "first_delivery_bytes": nbytes + pkg["bytes"],
        "receiver_sha256": pkg["sha256"],
        "receiver_members": pkg["members"],
        "roundtrips_verified": len(rows),
        "wire_sha256": sha(b"".join(frames)),
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument(
        "--ppmd",
        required=True,
        type=Path,
        help="7-Zip PPMd7 program built using the companion native/warm_ppmd.c and pinned 7zip C SDK",
    )
    parser.add_argument(
        "--prior",
        required=True,
        type=Path,
        help="The frozen uncompressed or .xz-compressed 4 MiB public weather prefix",
    )
    parser.add_argument(
        "--zstd-static", type=Path, default=Path("/usr/lib/x86_64-linux-gnu/libzstd.a")
    )
    parser.add_argument("--zstd", default="zstd")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    panel_data = args.panel.read_bytes()
    records = [
        json.loads(row)
        for row in (
            gzip.decompress(panel_data) if args.panel.suffix == ".gz" else panel_data
        ).splitlines()
    ]
    samples = [
        (r["id"], r["id"].split("-")[3][-3:], r["text"].encode("utf-8"), r["sha256"])
        for r in records
    ]
    if (
        not samples
        or len({r[3] for r in samples}) != len(samples)
        or any(sha(r[2]) != r[3] for r in samples)
    ):
        raise ValueError("Duplicate, corrupt or empty forecast panel")
    prior = args.prior.read_bytes()
    if args.prior.suffix == ".xz":
        prior = lzma.decompress(prior)
    if len(prior) != 4194304 or sha(prior) != PRIOR:
        raise ValueError("Wrong weather training prior")
    runtime = {
        "python": sys.version,
        "machine": platform.platform(),
        "libc": platform.libc_ver(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "zstd": run([args.zstd, "--version"]).decode().strip(),
        "libzstd_static_sha256": sha(args.zstd_static.read_bytes()),
        "ppmd_binary_sha256": sha(args.ppmd.read_bytes()),
        "public_weather_prior_sha256": PRIOR,
    }
    report = {}
    with tempfile.TemporaryDirectory(prefix="forecast-controls-") as tmp:
        work = Path(tmp)
        zdec = work / "zstd_unpack"
        run(
            [
                "cc",
                "-O3",
                "-s",
                str(ROOT / "zstd_unpack.c"),
                str(args.zstd_static),
                "-pthread",
                "-o",
                str(zdec),
            ]
        )
        runtime["zstd_decode_runtime"] = run(["ldd", str(zdec)]).decode()
        runtime["ppmd_runtime"] = run(["ldd", str(args.ppmd)]).decode()
        # The PPMd executable uses one immutable primed state. Each input is encoded
        # in its own fork, so no preceding forecast conditions the next frame.
        start = time.monotonic()
        prior_path = work / "weather.prior"
        prior_path.write_bytes(prior)
        encoded = run(
            [str(args.ppmd), "encode", "10", str(prior_path)],
            input=b"".join(frame(x[2]) for x in samples),
        )
        wires = list(packets(encoded))
        wrapper = b'#!/bin/sh\ncd "$(dirname "$0")"\nexec ./warm_ppmd decode 10 weather.prior\n'
        ppmd_dir = work / "ppmd"
        ppmd_dir.mkdir()
        ppack = output / "ppmd7-order10-4m.receiver.tar.xz"
        pkg = package(
            ppack,
            {
                "decode": (wrapper, 0o755),
                "warm_ppmd": (args.ppmd.read_bytes(), 0o755),
                "weather.prior": (prior, 0o644),
            },
        )
        with tarfile.open(ppack) as tar:
            tar.extractall(ppmd_dir, filter="data")
        restored = [
            body[4:]
            for body in packets(
                run([str(ppmd_dir / "decode")], input=b"".join(wires), cwd=ppmd_dir)
            )
        ]
        report["ppmd7-order10-4m"] = check_results(
            "ppmd7-order10-4m",
            samples,
            wires,
            restored,
            pkg,
            output,
            time.monotonic() - start,
        )
        for method, files in [
            ("zstd-19", {"zstd_unpack": (zdec.read_bytes(), 0o755)}),
            (
                "deflate-9",
                {
                    "deflate_unpack.py": (
                        (ROOT / "deflate_unpack.py").read_bytes(),
                        0o644,
                    )
                },
            ),
        ]:
            start = time.monotonic()
            capsule = output / f"{method}.receiver.tar.xz"
            pkg = package(capsule, files)
            recv = work / method
            recv.mkdir()
            with tarfile.open(capsule) as tar:
                tar.extractall(recv, filter="data")
            src, wire, out = work / "input", work / "frame", work / "restored"
            frames, decoded = [], []
            for record in samples:
                if out.exists():
                    out.unlink()
                src.write_bytes(record[2])
                if method == "zstd-19":
                    payload = run([args.zstd, "-q", "-19", "-T1", "-c", str(src)])
                    wire.write_bytes(payload)
                    run([str(recv / "zstd_unpack"), str(wire), str(out)], cwd=recv)
                else:
                    payload = zlib.compress(record[2], 9)
                    wire.write_bytes(payload)
                    run(
                        [
                            sys.executable,
                            "-IS",
                            str(recv / "deflate_unpack.py"),
                            str(wire),
                            str(out),
                        ],
                        cwd=recv,
                    )
                frames.append(payload)
                decoded.append(out.read_bytes())
            report[method] = check_results(
                method, samples, frames, decoded, pkg, output, time.monotonic() - start
            )
    result = {
        "panel_sha256": sha(panel_data),
        "runtime": runtime,
        "controls": report,
        "receiver_policy": "One independently delivered packet per bulletin. No previous forecast is available. PPMd includes its 4-byte transport length, original length, and CRC; zstd emits a full stock single frame with checksum and content size. DEFLATE uses a standalone zlib wrapper with Adler-32. For first delivery every receiver capsule is delivered once. Linux libc, /bin/sh and Python with its standard zlib are preinstalled; zstd and the weather dictionary are charged where used.",
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: {
                    j: v[j]
                    for j in (
                        "frame_bytes",
                        "receiver_bytes",
                        "first_delivery_bytes",
                        "roundtrips_verified",
                    )
                }
                for k, v in report.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
