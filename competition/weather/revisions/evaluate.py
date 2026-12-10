"""Encode successive bulletins and verify each newly unpacked subscriber archive."""

import argparse
import concurrent.futures
import hashlib
import importlib
import io
import json
import lzma
import multiprocessing
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path

import context_model
from receiver import U32, frame, model_runtime, ppmd, read_number, varint

HERE = Path(__file__).resolve().parent
ASSETS = None
ARMS = {
    "zlib-only": ("zlib", None),
    "zstd-patch": ("zstd", None),
    "edits-deflate": ("edits", None),
    "ppm-static-4m": ("frozen-ppm", "native-order10-4m"),
    "ppm-last": ("dynamic-ppm", None),
    "ppm-last-plus-4m": ("dynamic-ppm", "native-order10-4m"),
    "pooled-no-model": ("pool", None),
    "pooled-trained-q8": ("pool", "trained"),
    "pooled-pretrained-q8": ("pool", "pretrained"),
    "deflate-last": ("deflate-last", None),
    "pooled-empty-ppm": ("pooled-ppm", None),
    "pooled-plain1m-ppm": ("pooled-ppm", "native-order10-one-mib"),
    "pooled-plain4m-ppm": ("pooled-ppm", "native-order10-4m"),
    "ppm-last-plus-1m": ("dynamic-ppm", "native-order10-one-mib"),
    "pooled-trained-stack": ("stack", "trained"),
    "pooled-pretrained-stack": ("stack", "pretrained"),
    "xdelta3-vcdiff": ("xdelta", "none"),
    "xdelta3-lzma": ("xdelta", "lzma"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_members(source_mode):
    """Load the decoder code whose bytes count toward a new installation."""
    if source_mode == "readable":
        return {name: (HERE / name).read_bytes() for name in ("context_model.py", "receiver.py")}
    if source_mode != "measured":
        raise ValueError(f"Unknown receiver source: {source_mode}")
    archive = (HERE / "wire-v1" / "receiver-sources.tar.xz").read_bytes()
    if digest(archive) != "980da15097844bee4c3a3f54ebdfc7b5a3927d34c5ee7d9be84672bd9fbc3f87":
        raise ValueError("The registered receiver sources have changed")
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        return {name: files.extractfile(name).read() for name in ("context_model.py", "receiver.py")}


def package(destination, arm, source_mode="measured"):
    method, variant = ARMS[arm]
    sources = source_members(source_mode)
    members = {"receiver.py": sources["receiver.py"]}
    if method == "xdelta":
        members["xdelta3"] = (ASSETS / "xdelta3").read_bytes()
        members["liblzma.so.5"] = (ASSETS / "liblzma.so.5").read_bytes()
    if method in {"pool", "pooled-ppm", "zstd", "stack"}:
        members["zstd_decode"] = (ASSETS / "zstd_decode").read_bytes()
    if method in {"dynamic-ppm", "frozen-ppm", "pooled-ppm", "stack"}:
        members["warm_ppmd"] = (ASSETS / "warm_ppmd").read_bytes()
        prior_name = "native-order10-4m" if method == "stack" else variant
        if prior_name:
            if prior_name in ("native-order10-one-mib", "native-order10-4m"):
                bank = (ASSETS / "weather.prior").read_bytes()
                members["seed"] = bank[: 2**20] if prior_name.endswith("one-mib") else bank
            else:
                raise ValueError("Only the registered weather prefix is permitted")
    if method in {"pool", "stack"} and variant:
        directory = ASSETS / (variant + "-model")
        members["context_model.py"] = sources["context_model.py"]
        for name in ["fixed_frame.py", "rangecoder.py", "model.q8", "pieces.bin", "libqwen.so"]:
            members[name] = (directory / name).read_bytes()
    with tarfile.open(destination, "w:xz", preset=9 | lzma.PRESET_EXTREME, format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(members.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o755 if name in ("warm_ppmd", "zstd_decode", "xdelta3") else 0o644
            archive.addfile(member, io.BytesIO(data))
    return {k: digest(v) for k, v in members.items()}


def blocks(previous, current):
    """Find exact byte runs in the last bulletin and emit copy instructions and novel literals."""
    anchor_length = 12
    offsets_by_anchor = {}
    for position in range(len(previous) - anchor_length + 1):
        anchor = previous[position : position + anchor_length]
        offsets = offsets_by_anchor.setdefault(anchor, [])
        if len(offsets) < 12:
            offsets.append(position)
    operations = bytearray()
    literals = bytearray()
    position = 0
    literal_start = 0
    while position < len(current):
        match_length = 0
        best_offset = 0
        for prior_offset in offsets_by_anchor.get(current[position : position + anchor_length], ()):
            length = anchor_length
            while (
                position + length + 32 <= len(current)
                and prior_offset + length + 32 <= len(previous)
                and current[position + length : position + length + 32]
                == previous[prior_offset + length : prior_offset + length + 32]
            ):
                length += 32
            while (
                position + length < len(current)
                and prior_offset + length < len(previous)
                and current[position + length] == previous[prior_offset + length]
            ):
                length += 1
            if length > match_length:
                match_length = length
                best_offset = prior_offset
        if match_length < anchor_length:
            position += 1
            continue
        if position > literal_start:
            operations.extend(varint((position - literal_start) * 2))
            literals.extend(current[literal_start:position])
        operations.extend(varint(match_length * 2 + 1))
        operations.extend(varint(best_offset))
        position += match_length
        literal_start = position
    if position > literal_start:
        operations.extend(varint((position - literal_start) * 2))
        literals.extend(current[literal_start:position])
    compressed_operations = zlib.compress(bytes(operations), 9)
    return varint(len(compressed_operations)) + compressed_operations, bytes(literals)


def sender_tokenizer():
    """Only an encoder competing in neural modes needs Hugging Face tokenizers."""
    return importlib.import_module("tokenizers").Tokenizer.from_file(str(ASSETS / "tokenizer.json"))


def qwen_literals(raw, variant):
    directory = ASSETS / (variant + "-model")
    runtime = model_runtime(directory)
    tokenizer = sender_tokenizer()
    result = bytearray(varint(len(raw)))
    with runtime.open_model() as model:
        single_byte_ids = {piece[0]: index for index, piece in enumerate(model.pieces) if len(piece) == 1}
        for start in range(0, len(raw), 8192):
            chunk = raw[start : start + 8192]
            token_ids = context_model.token_ids_for_bytes(chunk, tokenizer, model.pieces, single_byte_ids)
            encoder = runtime.RangeEncoder()
            previous_token = 3
            for position, symbol in enumerate(token_ids):
                cdf = model.probabilities(position, previous_token)
                encoder.encode(cdf[symbol], cdf[symbol + 1] - cdf[symbol], runtime.TOTAL)
                previous_token = symbol
            encoded = encoder.finish()
            result.extend(varint(len(chunk)) + varint(len(token_ids)) + varint(len(encoded)) + encoded)
    return bytes(result)


def zstd_patch(previous, current):
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "base").write_bytes(previous)
        (directory / "current").write_bytes(current)
        return subprocess.run(
            ["zstd", "-q", "-19", "--patch-from=" + str(directory / "base"), "-c", directory / "current"],
            capture_output=True,
            check=True,
        ).stdout


def xdelta_patch(previous, current, category):
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "previous"
        ref.write_bytes(previous)
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LD_LIBRARY_PATH": str(ASSETS)}
        return subprocess.run(
            [ASSETS / "xdelta3", "-e", "-9", "-D", "-A", "-n", "-S", category, "-c", "-s", ref],
            input=current,
            capture_output=True,
            env=env,
            check=True,
        ).stdout


def encode_message(task):
    """Try the receiver’s eligible modes and send the shortest physical frame."""
    index, office, previous, current, arm, receiver_directory = task
    method, variant = ARMS[arm]
    start = time.monotonic()
    candidates = {}
    if previous is None:
        mode, body = b"S", zlib.compress(current, 9)
        previous = b""
    elif method in {"frozen-ppm", "dynamic-ppm"}:
        mode = b"F" if method == "frozen-ppm" else b"P"
        body = ppmd("encode", current, b"" if mode == b"F" else previous, receiver_directory)
    elif method == "xdelta":
        mode, body = b"X", xdelta_patch(previous, current, variant)
    else:
        if method in {"zlib", "pool", "pooled-ppm", "stack"}:
            candidates[b"N"] = zlib.compress(current, 9)
        if method in {"deflate-last", "pool", "pooled-ppm", "stack"}:
            compressor = zlib.compressobj(level=9, zdict=previous[-32768:])
            candidates[b"H"] = compressor.compress(current) + compressor.flush()
        if method in {"zstd", "pool", "pooled-ppm", "stack"}:
            candidates[b"D"] = zstd_patch(previous, current)
        if method in {"edits", "pool", "pooled-ppm", "stack"}:
            encoded_operations, literals = blocks(previous, current)
            compressor = zlib.compressobj(level=9, zdict=previous[-32768:])
            candidates[b"E"] = encoded_operations + compressor.compress(literals) + compressor.flush()
            if method in {"pool", "stack"} and variant:
                candidates[b"Q"] = encoded_operations + qwen_literals(literals, variant)
                stream = io.BytesIO(encoded_operations)
                operation_bytes = read_number(stream)
                compressed_operations = stream.read(operation_bytes)
                tokenizer = sender_tokenizer()
                candidates[b"C"] = encoded_operations + context_model.run(
                    previous, compressed_operations, literals, ASSETS / (variant + "-model"), tokenizer
                )
            if method in {"pooled-ppm", "stack"}:
                candidates[b"M"] = encoded_operations + ppmd("encode", literals, previous, receiver_directory)
        mode, body = min(candidates.items(), key=lambda item: (len(item[1]), item[0]))
    wire = frame(office, mode, previous, current, body)
    return (
        index,
        wire,
        mode.decode(),
        time.monotonic() - start,
        {mode_key.decode(): len(mode_body) for mode_key, mode_body in candidates.items()},
    )


def decode_office(decoder, indexed_frames):
    """Restore a chronological office stream in a process with only the decoder files."""
    process = subprocess.run(
        ["/usr/bin/python3", "-IS", decoder / "receiver.py"],
        input=b"".join(frame_bytes for _, frame_bytes in indexed_frames),
        capture_output=True,
        cwd=decoder,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode()[-1600:])
    received = io.BytesIO(process.stdout)
    bulletins = {}
    for index, _ in indexed_frames:
        length = U32.unpack(received.read(U32.size))[0]
        bulletins[index] = received.read(length)
    if received.read():
        raise ValueError("Extra decoded bulletin")
    return bulletins


def restore_all(archive, records, rows, jobs):
    by_office = {}
    for index, encoded, *_ in records:
        by_office.setdefault(rows[index]["group"], []).append((index, encoded))
    with tempfile.TemporaryDirectory() as temporary:
        decoder = Path(temporary)
        with tarfile.open(archive) as files:
            files.extractall(decoder, filter="data")
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            readers = [pool.submit(decode_office, decoder, by_office[office]) for office in sorted(by_office)]
            restored = {}
            for reader in readers:
                restored.update(reader.result())
    return restored


def measure(arm, rows, pairs, out, jobs, source_mode="measured"):
    target = out / arm
    target.mkdir()
    archive = target / "receiver.tar.xz"
    members = package(archive, arm, source_mode)
    sender = target / "sender"
    sender.mkdir()
    with tarfile.open(archive) as files:
        files.extractall(sender, filter="data")

    tasks = [
        (index, row["group"], previous, current, arm, sender)
        for index, (row, (previous, current)) in enumerate(zip(rows, pairs, strict=True))
    ]
    started = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=jobs, mp_context=multiprocessing.get_context("fork")
    ) as workers:
        result = list(workers.map(encode_message, tasks, chunksize=1))
    enc_wall = time.monotonic() - started
    wire = b"".join(record[1] for record in result)
    (target / "updates.bin").write_bytes(wire)

    started = time.monotonic()
    returned = restore_all(archive, result, rows, jobs)
    dec_wall = time.monotonic() - started
    details = []
    for (i, w, mode, seconds, choices), r, (old, new) in zip(result, rows, pairs, strict=True):
        raw = returned[i]
        if raw != new or digest(raw) != r["sha256"]:
            raise ValueError("Lossless check failed")
        details.append(
            {
                "forecast_id": Path(r["path"]).stem,
                "office": r["group"],
                "kind": "seed" if old is None else "revision",
                "prior_sha256": digest(old) if old is not None else None,
                "target_sha256": digest(new),
                "raw_bytes": len(new),
                "mode": mode,
                "frame_bytes": len(w),
                "frame_sha256": digest(w),
                "restored_sha256": digest(raw),
                "charged_header_bytes": 20,
                "actual_body_bytes_considered": choices,
                "encoder_worker_seconds": seconds,
            }
        )
    assert len(returned) == len(rows)
    (target / "per-message.jsonl").write_text("".join(json.dumps(v, sort_keys=True) + "\n" for v in details))
    seeds = [v for v in details if v["kind"] == "seed"]
    revisions = [v for v in details if v["kind"] == "revision"]

    def frame_bytes(messages):
        return sum(message["frame_bytes"] for message in messages)

    receipt = {
        "arm": arm,
        "cases": len(rows),
        "exact_decodes": len(details),
        "seeds": len(seeds),
        "revisions": len(revisions),
        "receiver_bytes": archive.stat().st_size,
        "receiver_sha256": digest(archive.read_bytes()),
        "receiver_members_sha256": members,
        "initial_seed_frame_bytes": frame_bytes(seeds),
        "revision_frame_bytes": frame_bytes(revisions),
        "total_frames_bytes": len(wire),
        "one_install_total_bytes": len(wire) + archive.stat().st_size,
        "source_bytes": sum(len(n) for _, n in pairs),
        "revision_source_bytes": sum(len(n) for o, n in pairs if o is not None),
        "wire_sha256": digest(wire),
        "per_message_sha256": digest((target / "per-message.jsonl").read_bytes()),
        "parallel_encode_wall_seconds": enc_wall,
        "parallel_office_streams_unpack_and_decode_wall_seconds": dec_wall,
        "maximum_parallel_offices": jobs,
        "revision_modes": {m: sum(x["mode"] == m for x in revisions) for m in sorted({x["mode"] for x in revisions})},
    }
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                k: receipt[k]
                for k in [
                    "arm",
                    "cases",
                    "receiver_bytes",
                    "initial_seed_frame_bytes",
                    "revision_frame_bytes",
                    "one_install_total_bytes",
                    "revision_modes",
                ]
            }
        )
        + "\n"
    )
    sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    frozen = json.loads((HERE / "protocol.json").read_bytes())
    default_arms = list(
        dict.fromkeys(
            [
                frozen["primary"],
                *frozen["attribution_baselines"],
                *frozen["direct_secondary"],
                *frozen["classical_comparators"],
            ]
        )
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=default_arms)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--receiver-source",
        choices=("measured", "readable"),
        default="measured",
        help="Ship the exact preregistered source or charge the readable release source",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ASSETS = args.assets.resolve()
    rows = [json.loads(x) for x in args.manifest.read_bytes().splitlines()]
    cache = {}
    pairs = []
    for row in rows:
        raw = (args.manifest.parent / row["path"]).read_bytes()
        if digest(raw) != row["sha256"]:
            raise ValueError("Source SHA mismatch")
        office = row["group"]
        pairs.append((cache.get(office), raw))
        cache[office] = raw
    for arm in args.arms:
        measure(arm, rows, pairs, args.output, args.jobs, args.receiver_source)
