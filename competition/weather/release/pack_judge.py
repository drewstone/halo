"""Make a deterministic weather checkpoint scorer with the selected panel embedded."""

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

CODE = (
    "build_decoder.py",
    "export.py",
    "fixed_frame.py",
    "fixed_qwen.c",
    "rangecoder.py",
    "score.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    raw = args.panel.read_bytes()
    records = [
        json.loads(line)
        for line in (
            gzip.decompress(raw) if args.panel.suffix == ".gz" else raw
        ).splitlines()
    ]
    if not records:
        raise ValueError("Empty panel")
    for row in records:
        if (
            hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != row["sha256"]
            or "-AFD" not in row["id"]
        ):
            raise ValueError("The NWS forecast and its recorded source digest differ")
    if args.panel.suffix != ".gz":
        raw = gzip.compress(raw, compresslevel=9, mtime=0)
    files = {name: (root / "fixedqwen" / name).read_bytes() for name in CODE}
    files.update({"panel.jsonl.gz": raw, "LICENSE": (root / "LICENSE").read_bytes()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.output.open("wb") as file,
        gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed,
    ):
        with tarfile.open(
            mode="w", fileobj=compressed, format=tarfile.USTAR_FORMAT
        ) as archive:
            for name, blob in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mtime, item.mode = len(blob), 0, 0o644
                archive.addfile(item, io.BytesIO(blob))
    print(f"{hashlib.sha256(args.output.read_bytes()).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
