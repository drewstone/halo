"""Prepare charged revision receiver files from public weather and matched integer checkpoints."""

import argparse
import hashlib
import json
import lzma
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def hash_bytes(buf):
    return hashlib.sha256(buf).hexdigest()


BASE_URL = "https://raw.githubusercontent.com/ip7z/7zip/d3296e39e1f1f92c7b41c0c3848e65640428d42d/C/"
WEATHER_SHA = "1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025"
NAMES = ("fixed_frame.py", "rangecoder.py", "pieces.bin", "libqwen.so", "model.q8")


def model(source, directory):
    directory.mkdir(exist_ok=True)
    if source.is_dir() and (source / "decoder.tar.xz").is_file():
        source = source / "decoder.tar.xz"
    if source.is_file():
        with tarfile.open(source) as archive:
            index = {v.name: v for v in archive if v.isfile()}
            for name in NAMES:
                data = archive.extractfile(index[name]).read()
                (directory / name).write_bytes(data)
    else:
        for name in NAMES:
            shutil.copyfile(source / name, directory / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--stock-q8", type=Path)
    parser.add_argument("--trained-q8", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--weather-prior", type=Path, default=ROOT / "native/weather-prior.raw.xz")
    parser.add_argument("--native-ppmd", type=Path)
    parser.add_argument("--native-zstd", type=Path)
    parser.add_argument("--xdelta3", type=Path)
    parser.add_argument("--liblzma", type=Path, default=Path("/usr/lib/x86_64-linux-gnu/liblzma.so.5"))
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--libzstd", type=Path, default=Path("/usr/lib/x86_64-linux-gnu/libzstd.a"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stock_q8:
        model(args.stock_q8, args.output / "pretrained-model")
    if args.trained_q8:
        model(args.trained_q8, args.output / "trained-model")
    if args.tokenizer:
        shutil.copyfile(args.tokenizer, args.output / "tokenizer.json")
    data = args.weather_prior.read_bytes()
    if args.weather_prior.suffix == ".xz":
        data = lzma.decompress(data)
    if len(data) != 4194304 or hash_bytes(data) != WEATHER_SHA:
        raise ValueError("Weather prior differs from its recorded sources")
    (args.output / "weather.prior").write_bytes(data)
    native = args.output / "warm_ppmd"
    if args.native_ppmd:
        shutil.copyfile(args.native_ppmd, native)
    else:
        sdk = args.sdk or args.output / "7zip"
        sdk.mkdir(exist_ok=True)
        hashes = json.loads((ROOT / "native/upstream-source-hashes.json").read_bytes())
        for name, checksum in hashes.items():
            f = sdk / name
            if not f.is_file():
                with urllib.request.urlopen(BASE_URL + name, timeout=40) as res:
                    f.write_bytes(res.read())
            if hash_bytes(f.read_bytes()) != checksum:
                raise ValueError("Pinned library source differs: " + name)
        subprocess.run(
            [
                "cc",
                "-O3",
                "-I",
                sdk,
                ROOT / "native/warm_ppmd.c",
                *[sdk / xdelta_executable for xdelta_executable in ("Ppmd7.c", "Ppmd7Enc.c", "Ppmd7Dec.c")],
                "-o",
                native,
            ],
            check=True,
        )
    native.chmod(0o755)
    zstd_decoder = args.output / "zstd_decode"
    if args.native_zstd:
        shutil.copyfile(args.native_zstd, zstd_decoder)
    else:
        subprocess.run(
            ["cc", "-O3", "-s", ROOT / "native/zstd_decode.c", args.libzstd, "-pthread", "-o", zstd_decoder],
            check=True,
        )
    zstd_decoder.chmod(0o755)
    if args.xdelta3:
        xdelta_executable = args.output / "xdelta3"
        shutil.copyfile(args.xdelta3, xdelta_executable)
        xdelta_executable.chmod(0o755)
        shutil.copyfile(args.liblzma, args.output / "liblzma.so.5")
    inputs = {
        str(f.relative_to(args.output)): hash_bytes(f.read_bytes())
        for f in sorted(args.output.rglob("*"))
        if f.is_file() and f.name != "input-sha256.json"
    }
    (args.output / "input-sha256.json").write_text(json.dumps(inputs, sort_keys=True, indent=2) + "\n")
