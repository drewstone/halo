"""Byte-oriented binary range coder (arithmetic coder), 32-bit range, carry-safe.

Design (derived from first principles; verified by randomized roundtrip tests):

Encoder state:
  low    : 32-bit value window (may transiently exceed 2^32; carry resolved immediately)
  range  : 32-bit (starts 0xFFFFFFFF, renormalized to stay >= 2^24)
  out    : finalized output bytes, prefixed by a 0x00 sentinel that absorbs
           impossible full-stream carries (stripped at flush)
  pending: held-back bytes (shifted out of the window but possibly still
           incrementable by a future carry). The LAST byte of `pending` is the
           most recently shifted byte; a carry increments it, cascading left
           through 0xFF bytes into `out`.

Semantics: the total code value F = out_bytes || pending || low_window (as bits).
encode(cum, freq, tot) narrows [low, low+range) to [low + r*cum, low + r*cum + r*freq)
with r = range // tot (integer). The dead zone [low + r*tot, low + range) is never
used by valid streams.

Decoder mirrors the encoder exactly: same r, same subtraction of r*cum, same
renormalization count (renorm depends only on `range`, identical on both sides).

Flush: 5 shifts (the 4 window bytes + 1 zero byte) — the decoder reads 4 bytes at
init plus one byte per renormalization, so 5 is always sufficient.
"""

TOP = 1 << 24
MASK32 = (1 << 32) - 1
MASK24 = (1 << 24) - 1


class RangeEncoder:
    __slots__ = ("low", "range", "out", "pending")

    def __init__(self):
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray([0])  # 0 sentinel (cascade absorber, stripped at finish)
        self.pending = bytearray()

    def _shift(self):
        t = (self.low >> 24) & 0xFF
        if t != 0xFF:
            self.out += self.pending
            self.pending = bytearray([t])
        else:
            self.pending.append(0xFF)
        self.low = (self.low & MASK24) << 8

    def _resolve_carry(self):
        if self.low > MASK32:
            # carry lands on the most recently shifted-out byte (pending's last),
            # cascading left through 0xFF bytes. pending[0] is always non-0xFF by
            # construction (the flush branch), so the cascade always stops inside
            # pending; the out/sentinel path below is belt-and-braces only.
            assert self.pending, "carry with empty pending (impossible: low starts at 0)"
            carry = 1
            idx = len(self.pending) - 1
            while carry:
                v = self.pending[idx] + carry
                self.pending[idx] = v & 0xFF
                carry = v >> 8
                idx -= 1
                if idx < 0 and carry:
                    oidx = len(self.out) - 1
                    while carry:
                        assert oidx >= 0, "carry exhausted sentinel"
                        v = self.out[oidx] + carry
                        self.out[oidx] = v & 0xFF
                        carry = v >> 8
                        oidx -= 1
                    break
            self.low &= MASK32

    def encode(self, cum, freq, tot):
        """Encode one symbol with quantized interval [cum, cum+freq) out of tot.

        Requires 0 <= cum, 1 <= freq, cum+freq <= tot, tot <= 2^16 (so r >= 256
        with range >= 2^24; range never underflows).
        """
        r = self.range // tot
        self.low += r * cum
        self._resolve_carry()
        self.range = r * freq
        while self.range < TOP:
            self._shift()
            self.range <<= 8
        assert self.range <= 0xFFFFFFFF

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift()
        self.out += self.pending
        self.pending = bytearray()
        assert self.out[0] == 0, "sentinel consumed: full-stream carry (should be impossible)"
        return bytes(self.out[1:])


class RangeDecoder:
    __slots__ = ("range", "code", "stream", "pos")

    def __init__(self, stream: bytes, pos: int = 0):
        self.stream = stream
        self.pos = pos
        self.range = 0xFFFFFFFF
        self.code = 0
        for _ in range(4):
            self.code = (self.code << 8) | self._next()

    def _next(self) -> int:
        if self.pos < len(self.stream):
            b = self.stream[self.pos]
            self.pos += 1
            return b
        return 0  # reading past the end is allowed (encoder flush guarantees enough)

    def decode_value(self, tot: int) -> int:
        """Return v in [0, tot): the cumulative-frequency slot to resolve.

        For a valid stream, v always lands inside a real symbol interval; v == tot
        indicates a corrupt stream (dead zone) and is clamped defensively.
        """
        r = self.range // tot
        v = self.code // r
        if v >= tot:
            v = tot - 1  # corrupt stream clamp; asserted against in tests
        return v

    def update(self, cum, freq, tot):
        """Consume the resolved symbol's interval (mirror of the encoder's encode()).

        Must be called with the same `tot` as decode_value and before any other call.
        """
        r = self.range // tot
        assert r >= 1 and freq >= 1
        self.code -= r * cum
        self.range = r * freq
        while self.range < TOP:
            self.code = (self.code << 8) | self._next()
            self.range <<= 8
        assert self.range <= 0xFFFFFFFF
