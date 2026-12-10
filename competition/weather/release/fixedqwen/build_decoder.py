"""Build an integer TinyQwen decoder and count its complete transmitted capsule."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from export import export

ROOT = Path(__file__).resolve().parent
LIBRARIES = {("Linux", "x86_64"): ("libqwen.so", "-shared"), ("Darwin", "arm64"): ("libqwen.dylib", "-dynamiclib")}


def pack(directory, archive_path):
    with tarfile.open(archive_path, "w:xz", format=tarfile.USTAR_FORMAT, preset=9) as archive:
        for path in sorted(directory.iterdir()):
            info = tarfile.TarInfo(path.name)
            info.mode, info.mtime, info.size = 0o644, 0, path.stat().st_size
            with path.open("rb") as source:
                archive.addfile(info, source)


def build(checkpoint, output, companion, weight_bits=8, parallel_receiver=False):
    platform_key = (platform.system(), platform.machine())
    if platform_key not in LIBRARIES:
        raise ValueError(f"Unsupported receiver target {platform_key}")
    library, linker_flag = LIBRARIES[platform_key]
    other = next(name for name, _ in LIBRARIES.values() if name != library)
    if companion and companion.name != other:
        raise ValueError(f"Expected the other receiver library to be called {other}")
    output.mkdir(parents=True, exist_ok=False)
    try:
        with TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "receiver"
            stage.mkdir()
            export(checkpoint, stage, weight_bits)
            receiver_files = ["fixed_frame.py", "rangecoder.py"]
            if parallel_receiver:
                receiver_files.append("parallel_decode.py")
            for file in receiver_files:
                shutil.copyfile(ROOT / file, stage / file)
            subprocess.run(
                [
                    os.environ.get("CC", "cc"),
                    "-O3",
                    "-std=c11",
                    "-fPIC",
                    linker_flag,
                    str(ROOT / "fixed_qwen.c"),
                    "-o",
                    library,
                ],
                cwd=stage,
                check=True,
            )
            if companion:
                shutil.copyfile(companion, stage / other)
            archive = Path(tmp) / "decoder.tar.xz"
            pack(stage, archive)
            stage.rename(output / "receiver")
            archive.rename(output / "decoder.tar.xz")
    except Exception:
        # This invocation exclusively created the directory and owns its partial files.
        shutil.rmtree(output)
        raise
    archive = output / "decoder.tar.xz"
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"decoder_bytes": archive.stat().st_size, "decoder_sha256": digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path, help="new directory outside the repository")
    parser.add_argument(
        "--companion-library", type=Path, help="optional library built from the same source on the other OS"
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        choices=(4, 8),
        default=8,
        help="signed per-row precision; both formats use the same integer receiver",
    )
    parser.add_argument(
        "--parallel-receiver", action="store_true", help="pay for an additional multicore decoder in the capsule"
    )
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(
            build(
                args.checkpoint.resolve(),
                args.output.resolve(),
                args.companion_library,
                args.weight_bits,
                args.parallel_receiver,
            )
        )
        + "\n"
    )
