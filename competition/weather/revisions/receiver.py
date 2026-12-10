"""NOAA revision receiver for a CPython 3.12+ x86-64 Linux subscriber."""

import bisect
import importlib
import io
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
U32 = struct.Struct(">I")
HEADER = struct.Struct(">3scIII")


def crc(data):
    return zlib.crc32(data) & 0xFFFFFFFF


def varint(number):
    encoded = bytearray()
    while number >= 128:
        encoded.append((number & 127) | 128)
        number >>= 7
    encoded.append(number)
    return bytes(encoded)


def read_number(stream):
    number = 0
    for shift in range(0, 63, 7):
        raw = stream.read(1)
        if not raw:
            raise ValueError("Truncated number")
        byte = raw[0]
        number |= (byte & 127) << shift
        if byte < 128:
            return number
    raise ValueError("Oversized number")


def frame(office, mode, previous, current, data):
    header = HEADER.pack(office.encode("ascii"), mode, crc(previous), crc(current), len(current))
    return U32.pack(len(header) + len(data)) + header + data


def call_native(argv, source):
    wire = subprocess.run(argv, input=U32.pack(len(source)) + source, capture_output=True, check=True).stdout
    if len(wire) < 4 or U32.unpack_from(wire)[0] != len(wire) - 4:
        raise ValueError("Native codec returned an invalid frame")
    return wire[4:]


def ppmd(mode, source, previous, root=ROOT):
    with tempfile.TemporaryDirectory() as tmp:
        seed = Path(tmp) / "dictionary"
        static = (root / "seed").read_bytes() if (root / "seed").exists() else b""
        seed.write_bytes(static + previous)
        return call_native([root / "warm_ppmd", mode, "10", seed], source)


def delta_zstd(source, previous):
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "previous"
        ref.write_bytes(previous)
        return call_native([ROOT / "zstd_decode", ref], source)


def xdelta_decode(source, previous):
    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "previous"
        reference.write_bytes(previous)
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LD_LIBRARY_PATH": str(ROOT)}
        return subprocess.run(
            [ROOT / "xdelta3", "-d", "-D", "-R", "-c", "-s", reference],
            input=source,
            capture_output=True,
            env=env,
            check=True,
        ).stdout


def local_module(name, directory):
    """Look up a decoder provided by the selected receiver installation."""
    directory = str(directory)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return importlib.import_module(name)


def model_runtime(directory):
    """Bind the fixed-point model reader to this arm's selected weights."""
    runtime = local_module("fixed_frame", directory)
    runtime.ROOT = Path(directory)
    return runtime


def decode_literals(data):
    runtime = model_runtime(ROOT)

    stream = io.BytesIO(data)
    raw_length = read_number(stream)
    restored = bytearray()
    with runtime.open_model() as model:
        while len(restored) < raw_length:
            block_length = read_number(stream)
            token_count = read_number(stream)
            wire_length = read_number(stream)
            if not 0 < token_count <= block_length <= min(8192, raw_length - len(restored)):
                raise ValueError("Invalid literal block")
            coded = stream.read(wire_length)
            if len(coded) != wire_length:
                raise ValueError("Truncated literal block")
            decoder = runtime.RangeDecoder(coded)
            before = len(restored)
            previous = 3
            for position in range(token_count):
                cdf = model.probabilities(position, previous)
                token = bisect.bisect_right(cdf, decoder.decode_value(runtime.TOTAL)) - 1
                decoder.update(cdf[token], cdf[token + 1] - cdf[token], runtime.TOTAL)
                restored.extend(model.pieces[token])
                previous = token
            if len(restored) - before != block_length:
                raise ValueError("Wrong length on literal block")
    if stream.read():
        raise ValueError("Trailing literal data")
    return restored


def edit_patch(previous, body, mode):
    wire = io.BytesIO(body)
    op_length = read_number(wire)
    ops = io.BytesIO(zlib.decompress(wire.read(op_length)))
    if mode == b"Q":
        literals = io.BytesIO(decode_literals(wire.read()))
    elif mode == b"M":
        literals = io.BytesIO(ppmd("decode", wire.read(), previous))
    else:
        state = zlib.decompressobj(zdict=previous[-32768:])
        literals = io.BytesIO(state.decompress(wire.read()) + state.flush())
    restored = bytearray()
    while ops.tell() < len(ops.getbuffer()):
        code = read_number(ops)
        length = code >> 1
        if code % 2:
            offset = read_number(ops)
            raw = previous[offset : offset + length]
        else:
            raw = literals.read(length)
        if len(raw) != length:
            raise ValueError("Truncated copy or literals")
        restored.extend(raw)
    if literals.read():
        raise ValueError("Unused literals")
    return bytes(restored)


def decode(record, previous):
    if len(record) < 4 + HEADER.size or len(record) - 4 != U32.unpack_from(record)[0]:
        raise ValueError("Invalid envelope")
    office, mode, prior_crc, target_crc, raw_length = HEADER.unpack_from(record, 4)
    if crc(previous) != prior_crc:
        raise ValueError("Wrong reference bulletin")
    body = record[4 + HEADER.size :]
    if mode in (b"S", b"N"):
        restored = zlib.decompress(body)
    elif mode == b"D":
        restored = delta_zstd(body, previous)
    elif mode == b"X":
        restored = xdelta_decode(body, previous)
    elif mode in (b"E", b"Q", b"M"):
        restored = edit_patch(previous, body, mode)
    elif mode == b"C":
        context_model = local_module("context_model", ROOT)

        stream = io.BytesIO(body)
        op_length = read_number(stream)
        ops = stream.read(op_length)
        restored = context_model.run(previous, ops, stream.read(), ROOT)
    elif mode == b"H":
        state = zlib.decompressobj(zdict=previous[-32768:])
        restored = state.decompress(body) + state.flush()
    elif mode == b"P":
        restored = ppmd("decode", body, previous)
    elif mode == b"F":
        restored = ppmd("decode", body, b"")
    else:
        raise ValueError("Unknown revision codec")
    if len(restored) != raw_length or crc(restored) != target_crc:
        raise ValueError("Corrupt bulletin")
    return office.decode("ascii"), restored


if __name__ == "__main__":
    # One independent receiver process, no source-path access, consumes complete framed stream.
    offices = {}
    while prefix := sys.stdin.buffer.read(4):
        if len(prefix) != 4:
            raise ValueError("Short prefix")
        n = U32.unpack(prefix)[0]
        record = prefix + sys.stdin.buffer.read(n)
        office = HEADER.unpack_from(record, 4)[0].decode("ascii")
        decoded_office, bulletin = decode(record, offices.get(office, b""))
        offices[decoded_office] = bulletin
        sys.stdout.buffer.write(U32.pack(len(bulletin)) + bulletin)
