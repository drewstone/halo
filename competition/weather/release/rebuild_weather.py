"""Reconstruct the registered TinyQwen forecast training JSONL from public NWS archives."""

import argparse
import gzip
import hashlib
import io
import json
import re
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

TOKENIZER_URL = "https://huggingface.co/MehTheHedgehog/TinyQwen3-1.8M-Base/resolve/0cd1910958db7ddf90760a050001b92b6c5a0ffc/tokenizer.json"
TOKENIZER_SHA = "b43c4972b337a7cb89449c0e3051625756a62d4fcf97a2683a2852da2755f6d9"
SOURCES = "nws-office-months.jsonl"
SOURCES_SHA = "1dee291163b0e6288c5f176bd56bb67449f7bfdbc7576094e50ec3cf268d6134"
INDICES = "forecast-chunk-indices.u32le.gz"
INDICES_SHA = "719684bdc9cf53eda54d6a37cdf3b857ec172c42091d024df7aea2d49dc05161"
TRAIN_SHA = "e7f8f3a262a4f4e9c8323fa63dc72cc480b2ea788fe1e8c394e4cb88590c961f"


def check(data, expected):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"Expected SHA-256 {expected}, received {digest}")
    return data


def download(url):
    return subprocess.check_output(
        [
            "curl",
            "--silent",
            "--show-error",
            "--location",
            "--fail",
            "--retry",
            "3",
            "--max-time",
            "120",
            url,
        ]
    )


def accept_cached(path, digest, producer, offline):
    if path.exists():
        return check(path.read_bytes(), digest)
    if offline:
        raise FileNotFoundError(f"Offline source cache is missing {path.name}")
    data = check(producer(), digest)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        target.write(data)
        tmp = Path(target.name)
    tmp.replace(path)
    return data


def canonical_month(row, cache, offline):
    def pull():
        body = download(row["url"])
        office = row["office"].encode("ascii")
        boundary = rb"(?m)^(?=FXUS\d\d [A-Z]{4}(?:\s+\d{6})?\r?\nAFD" + office + rb")"
        header = rb"(?s)^FXUS\d\d ([A-Z]{4})\s*(\d{6})?\s*\r?\nAFD" + office
        return b"\n".join(
            part.rstrip() + b"\n"
            for part in re.split(boundary, body)
            if re.match(header, part)
        )

    raw = accept_cached(cache / row["file"], row["sha256"], pull, offline)
    if len(raw) != row["bytes"]:
        raise ValueError("Forecast source byte count differs from the manifest")
    return io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace").read()


def chunks(text, tokenizer):
    # Traverse the source blocks and their bisections right-to-left, as registered.
    pending = [text[start : start + 480] for start in range(0, len(text), 480)]
    while pending:
        item = pending.pop()
        if len(tokenizer.encode(item, add_special_tokens=False).ids) <= 255:
            yield item
        else:
            mid = len(item) // 2
            pending.extend((item[:mid], item[mid:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, default=Path(__file__).resolve().parent / "sources"
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    tokenizer_bytes = (
        check(args.tokenizer.read_bytes(), TOKENIZER_SHA)
        if args.tokenizer
        else accept_cached(
            args.cache / "tokenizer.json",
            TOKENIZER_SHA,
            lambda: download(TOKENIZER_URL),
            args.offline,
        )
    )
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    source_rows = [
        json.loads(line)
        for line in check(
            (args.sources / SOURCES).read_bytes(), SOURCES_SHA
        ).splitlines()
    ]
    source_rows.sort(key=lambda row: row["file"])
    index_bytes = gzip.decompress(
        check((args.sources / INDICES).read_bytes(), INDICES_SHA)
    )
    indices = [i for (i,) in struct.iter_unpack("<I", index_bytes)]
    if (
        len(source_rows) != 225
        or len(indices) != 71462
        or len(set(indices)) != len(indices)
    ):
        raise ValueError(
            "Office-month inventory or selected weather chunks differ from the release"
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        text = "\n".join(
            pool.map(
                lambda row: canonical_month(row, args.cache, args.offline), source_rows
            )
        )
    order = {source_index: position for position, source_index in enumerate(indices)}
    selected = [None] * len(indices)
    count = 0
    for count, chunk in enumerate(chunks(text, tokenizer), 1):
        if (position := order.get(count - 1)) is not None:
            selected[position] = chunk
    if count != 494253 or any(row is None for row in selected):
        raise ValueError(
            "Forecast candidate enumeration differs from the registered sources"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            digest = hashlib.sha256()
            for row in selected:
                line = (json.dumps({"text": row}, ensure_ascii=True) + "\n").encode(
                    "ascii"
                )
                output.write(line)
                digest.update(line)
            if output.tell() != 28532686 or digest.hexdigest() != TRAIN_SHA:
                raise ValueError("Rebuilt weather training file failed its digest")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(args.output)
    print(f"{TRAIN_SHA}  {args.output}")


if __name__ == "__main__":
    main()
