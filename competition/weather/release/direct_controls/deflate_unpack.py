"""Decode exactly one zlib-wrapped DEFLATE packet from a file using standard Python."""

import sys
import zlib
from pathlib import Path

source, target = map(Path, sys.argv[1:3])
decoder = zlib.decompressobj()
data = decoder.decompress(source.read_bytes()) + decoder.flush()
if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
    raise ValueError("Expected one complete, standalone zlib stream")
target.write_bytes(data)
