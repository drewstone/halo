"""Range-code introduced spans after replaying already-reconstructed local context."""

import bisect
import io
import zlib

from receiver import model_runtime, read_number


def token_ids_for_bytes(data, tokenizer, pieces, single_byte_ids):
    """Preserve the literal bytes even when the standard tokenizer normalizes text."""
    try:
        token_ids = tokenizer.encode(data.decode("utf8"), add_special_tokens=False).ids
    except UnicodeDecodeError:
        token_ids = []
    if token_ids and b"".join(pieces[token_id] for token_id in token_ids) == data:
        return token_ids
    return [single_byte_ids[byte] for byte in data]


def context_tokens(prefix, pieces_by_first_byte):
    """Recover local context from the bytes that both parties have already restored."""
    borrowed = []
    offset = 0
    while offset < len(prefix):
        for piece, token_id in pieces_by_first_byte[prefix[offset]]:
            if prefix.startswith(piece, offset):
                borrowed.append(token_id)
                offset += len(piece)
                break
        else:
            raise ValueError("A byte is missing from the vocabulary")
    return borrowed[-32:]


def run(previous, packed_operations, data, model_directory, tokenizer=None):
    runtime = model_runtime(model_directory)
    encode = tokenizer is not None
    source = io.BytesIO(data) if encode else None
    coder = runtime.RangeEncoder() if encode else runtime.RangeDecoder(data)
    output = bytearray()
    operations = io.BytesIO(zlib.decompress(packed_operations))
    with runtime.open_model() as model:
        pieces_by_first_byte = {}
        single_byte_ids = {}
        for token_id, piece in enumerate(model.pieces):
            pieces_by_first_byte.setdefault(piece[0], []).append((piece, token_id))
            if len(piece) == 1:
                single_byte_ids[piece[0]] = token_id
        for candidates in pieces_by_first_byte.values():
            candidates.sort(key=lambda candidate: (-len(candidate[0]), candidate[1]))
        while operations.tell() < len(operations.getbuffer()):
            operation = read_number(operations)
            length = operation >> 1
            if operation & 1:
                offset = read_number(operations)
                copied = previous[offset : offset + length]
                if len(copied) != length:
                    raise ValueError("Copy extends beyond previous bulletin")
                output.extend(copied)
                continue
            prefix = bytes(output[-96:])
            cdf = model.probabilities(0, 3)
            position = 0
            for token_id in context_tokens(prefix, pieces_by_first_byte):
                position += 1
                cdf = model.probabilities(position, token_id)
            if encode:
                span = source.read(length)
                if len(span) != length:
                    raise ValueError("Truncated inserted span")
                token_ids = token_ids_for_bytes(span, tokenizer, model.pieces, single_byte_ids)
                for token_id in token_ids:
                    coder.encode(cdf[token_id], cdf[token_id + 1] - cdf[token_id], runtime.TOTAL)
                    position += 1
                    cdf = model.probabilities(position, token_id)
                output.extend(span)
            else:
                end = len(output) + length
                while len(output) < end:
                    token_id = bisect.bisect_right(cdf, coder.decode_value(runtime.TOTAL)) - 1
                    coder.update(cdf[token_id], cdf[token_id + 1] - cdf[token_id], runtime.TOTAL)
                    output.extend(model.pieces[token_id])
                    position += 1
                    cdf = model.probabilities(position, token_id)
                if len(output) != end:
                    raise ValueError("Decoded token crosses the inserted span")
    if encode and source.read():
        raise ValueError("Unconsumed literal bytes")
    return coder.finish() if encode else bytes(output)
