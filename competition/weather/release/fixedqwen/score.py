"""Score one Qwen3-1.8M model on complete weather bulletins using actual Q8 wire frames."""

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from build_decoder import build

BASE = "MehTheHedgehog/TinyQwen3-1.8M-Base@0cd1910958db7ddf90760a050001b92b6c5a0ffc"
MODEL_FILES = ["config.json", "tokenizer.json", "model.safetensors"]
TOKENIZER_SHA = "b43c4972b337a7cb89449c0e3051625756a62d4fcf97a2683a2852da2755f6d9"
DEFAULT_PANEL = Path(__file__).with_name("panel.jsonl.gz")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def model_directory(spec):
    local = Path(spec).expanduser()
    if not local.is_dir():
        repo, at, rev = spec.rpartition("@")
        if (
            not at
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
            or not re.fullmatch(r"[a-f0-9]{40}", rev)
        ):
            raise ValueError(
                "Pass a local model directory or owner/model@40-hex-Hub-revision"
            )
        local = Path(
            snapshot_download(
                repo, revision=rev, allow_patterns=MODEL_FILES, token=False
            )
        )
    if any(not (local / name).is_file() for name in MODEL_FILES):
        raise ValueError(
            "The selected model lacks a required config, tokenizer, or weights file"
        )
    if sha((local / "tokenizer.json").read_bytes()) != TOKENIZER_SHA:
        raise ValueError("The fixed TinyQwen encoder requires the registered tokenizer")
    return local.resolve()


def read_panel(panel):
    opener = gzip.open if panel.name.endswith(".gz") else open
    seen_ids = set()
    seen_digests = set()
    with opener(panel, "rt", encoding="utf-8") as data:
        for line in data:
            item = json.loads(line)
            identifier = item["id"]
            parts = identifier.split("-")
            if (
                len(parts) < 4
                or not re.fullmatch(r"\d{12}", parts[0])
                or not re.fullmatch(r"AFD[A-Z0-9]{3}", parts[3])
            ):
                raise ValueError(
                    f"Expected a timestamped NWS AFD identifier, got {identifier}"
                )
            office = parts[3][-3:]
            raw = item["text"].encode("utf-8")
            digest = sha(raw)
            if (
                not raw
                or digest != item["sha256"]
                or digest in seen_digests
                or identifier in seen_ids
            ):
                raise ValueError(f"Duplicate, empty or corrupt bulletin {identifier}")
            seen_ids.add(identifier)
            seen_digests.add(digest)
            yield identifier, office, raw, digest
    if not seen_ids:
        raise ValueError("The weather evaluation panel is empty")


def score(model, panel, scratch, workers, seed):
    start = time.monotonic()
    export = scratch / "export"
    capsule = build(model, export, companion=None)
    receiver = scratch / "received"
    with tarfile.open(export / "decoder.tar.xz") as stream:
        stream.extractall(receiver, filter="data")
    items = list(read_panel(panel))

    def roundtrip(entry):
        identifier, office, raw, digest = entry
        with TemporaryDirectory(dir=scratch) as job:
            folder = Path(job)
            original, frame, decoded = (
                folder / name for name in ("source", "frame", "restored")
            )
            original.write_bytes(raw)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(export / "receiver/fixed_frame.py"),
                    "encode",
                    str(original),
                    str(frame),
                    str(model / "tokenizer.json"),
                ],
                cwd=folder,
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    str(receiver / "fixed_frame.py"),
                    "decode",
                    str(frame),
                    str(decoded),
                ],
                cwd=folder,
                check=True,
            )
            restored = decoded.read_bytes()
            if restored != raw or sha(restored) != digest:
                raise ValueError(f"Decoded bytes differ for {identifier}")
            wire = frame.read_bytes()
        zipped = gzip.compress(raw, compresslevel=9, mtime=0)
        if gzip.decompress(zipped) != raw:
            raise ValueError(f"Gzip also failed to restore {identifier}")
        return {
            "id": identifier,
            "office": office,
            "sha256": digest,
            "raw_bytes": len(raw),
            "frame_bytes": len(wire),
            "frame_sha256": sha(wire),
            "installed_gzip_frame_bytes": len(zipped),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(roundtrip, items))
    wire_bytes = sum(row["frame_bytes"] for row in records)
    return {
        "metric": "independent_fixed_q8_frame_bytes",
        "seed": seed,
        "workers": workers,
        "files_sha256": {
            name: sha((model / name).read_bytes()) for name in MODEL_FILES
        },
        "panel_sha256": sha(panel.read_bytes()),
        "bulletins": len(records),
        "offices": len({r["office"] for r in records}),
        "raw_bytes": sum(row["raw_bytes"] for row in records),
        "frame_bytes": wire_bytes,
        "installed_gzip_frame_bytes": sum(
            row["installed_gzip_frame_bytes"] for row in records
        ),
        "roundtrips_verified": len(records),
        **capsule,
        "first_delivery_bytes": capsule["decoder_bytes"] + wire_bytes,
        "elapsed_seconds": time.monotonic() - start,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        nargs="?",
        default=BASE,
        help="local model directory or public owner/name@commit",
    )
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=4)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Report the seeded invocation. The integer codec is deterministic.",
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="qwen-forecast-") as temporary:
        result = score(
            model_directory(args.model),
            args.panel.resolve(),
            Path(temporary),
            args.workers,
            args.seed,
        )
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
