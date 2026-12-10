"""Full-context TinyQwen3 encoding and decoding with identical integer operations on 64-bit ARM and x86."""

import ctypes
import hashlib
import platform
import struct
import sys
import threading
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path

from rangecoder import RangeDecoder, RangeEncoder

ROOT = Path(__file__).resolve().parent
HEADER = struct.Struct("<4sQI32s")
RECORD = struct.Struct("<III")
BLOCK = 8192
VOCAB = 1024
TOTAL = 65536
MODEL_LOCK = threading.Lock()


class Qwen:
    def __init__(self):
        library = {("Linux", "x86_64"): "libqwen.so", ("Darwin", "arm64"): "libqwen.dylib"}[
            platform.system(), platform.machine()
        ]
        self.lib = ctypes.CDLL(str(ROOT / library))
        self.lib.open_qwen.argtypes = [ctypes.c_char_p]
        self.lib.open_qwen.restype = ctypes.c_int
        self.lib.qwen_cdf.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
        self.lib.qwen_cdf.restype = ctypes.c_int
        self.cdf = (ctypes.c_uint32 * (VOCAB + 1))()
        self.pieces = []
        with (ROOT / "pieces.bin").open("rb") as f:
            for _ in range(VOCAB):
                n = struct.unpack("<H", f.read(2))[0]
                piece = f.read(n)
                if len(piece) != n or n == 0:
                    raise ValueError("Truncated or empty token in byte dictionary")
                self.pieces.append(piece)
            if f.read(1):
                raise ValueError("Invalid byte dictionary")

        self.lib.close_qwen.argtypes = []
        self.lib.close_qwen.restype = None
        if self.lib.open_qwen(bytes(ROOT / "model.q8")):
            raise ValueError("Fixed-point model could not be loaded")

    def probabilities(self, i, previous):
        token = 3 if i == 0 else previous
        pos = 0 if i == 0 else (i - 1) % 255
        if self.lib.qwen_cdf(token, pos, self.cdf):
            raise ArithmeticError("Invalid integer frequencies")
        return self.cdf


@contextmanager
def open_model():
    # The native cache belongs to one stream at a time.
    with MODEL_LOCK:
        model = Qwen()
        try:
            yield model
        finally:
            model.lib.close_qwen()


def encode(raw, tokenizer_path):
    # The cold decoder runs under Python -S with only the standard library.
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(tokenizer_path))
    with open_model() as model:
        singles = {s[0]: i for i, s in enumerate(model.pieces) if len(s) == 1}
        nblocks = (len(raw) + BLOCK - 1) // BLOCK
        out = bytearray(HEADER.pack(b"HQ81", len(raw), nblocks, hashlib.sha256(raw).digest()))
        for start in range(0, len(raw), BLOCK):
            block = raw[start : start + BLOCK]
            try:
                ids = tok.encode(block.decode("utf-8"), add_special_tokens=False).ids
            except UnicodeDecodeError:
                ids = []
            if not ids or b"".join(model.pieces[x] for x in ids) != block:
                ids = [singles[x] for x in block]
            coder = RangeEncoder()
            previous = 3
            for i, token in enumerate(ids):
                row = model.probabilities(i, previous)
                coder.encode(row[token], row[token + 1] - row[token], TOTAL)
                previous = token
            wire = coder.finish()
            out.extend(RECORD.pack(len(block), len(ids), len(wire)))
            out.extend(wire)
        return bytes(out)


def decode(wire):
    magic, nbytes, nblocks, expected = HEADER.unpack_from(wire)
    if magic != b"HQ81" or nblocks != (nbytes + BLOCK - 1) // BLOCK:
        raise ValueError("Invalid integer-Qwen frame")
    with open_model() as model:
        output = bytearray()
        start = HEADER.size
        for block_no in range(nblocks):
            blen, count, csize = RECORD.unpack_from(wire, start)
            start += RECORD.size
            if blen != min(BLOCK, nbytes - block_no * BLOCK) or not 0 < count <= blen or start + csize > len(wire):
                raise ValueError("Invalid block record")
            coder = RangeDecoder(wire[start : start + csize])
            start += csize
            prior = 3
            before = len(output)
            for i in range(count):
                row = model.probabilities(i, prior)
                token = bisect_right(row, coder.decode_value(TOTAL)) - 1
                coder.update(row[token], row[token + 1] - row[token], TOTAL)
                output.extend(model.pieces[token])
                prior = token
            if len(output) - before != blen:
                raise ValueError("Decoded block length differs")
        if start != len(wire) or len(output) != nbytes or hashlib.sha256(output).digest() != expected:
            raise ValueError("Plaintext digest, length, or framing differs")
        return bytes(output)


if __name__ == "__main__":
    mode, src, dst, *extra = sys.argv[1:]
    raw = Path(src).read_bytes()
    if mode == "encode" and len(extra) == 1:
        result = encode(raw, Path(extra[0]))
    elif mode == "decode" and not extra:
        result = decode(raw)
    else:
        raise SystemExit("Expected encode IN OUT TOKENIZER or decode IN OUT")
    Path(dst).write_bytes(result)
