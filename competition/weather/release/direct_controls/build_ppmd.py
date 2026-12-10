"""Build this experiment's independent PPMd7 receiver from the pinned 7-Zip C sources."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = "https://raw.githubusercontent.com/ip7z/7zip/d3296e39e1f1f92c7b41c0c3848e65640428d42d/C/"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--sdk-cache", required=True, type=Path)
    args = ap.parse_args()
    args.sdk_cache.mkdir(exist_ok=True, parents=True)
    pins = json.loads((ROOT / "native/upstream-source-hashes.json").read_bytes())
    for name, expected in sorted(pins.items()):
        if Path(name).name != name:
            raise ValueError("Invalid SDK source filename")
        f = args.sdk_cache / name
        if not f.exists():
            b = subprocess.check_output(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "2",
                    UPSTREAM + name,
                ]
            )
            if hashlib.sha256(b).hexdigest() != expected:
                raise ValueError(
                    f"Fetched 7-Zip source {name} differs from its registered digest"
                )
            f.write_bytes(b)
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"Cached 7-Zip source {name} differs from its registered digest"
            )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    files = [args.sdk_cache / n for n in ("Ppmd7.c", "Ppmd7Enc.c", "Ppmd7Dec.c")]
    subprocess.run(
        [
            "cc",
            "-O3",
            "-I",
            args.sdk_cache,
            ROOT / "native/warm_ppmd.c",
            *files,
            "-o",
            args.output,
        ],
        check=True,
    )
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
