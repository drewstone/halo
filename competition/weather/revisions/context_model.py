"""Range-code introduced spans after replaying already-reconstructed local context."""
import bisect
import io
import sys
import zlib
from pathlib import Path


def run(previous, packed_operations, data, model_directory, tokenizer=None):
    from receiver import read_number
    sys.path.insert(0,str(model_directory))
    import fixed_frame
    from rangecoder import RangeEncoder, RangeDecoder
    fixed_frame.ROOT=Path(model_directory)
    encode=tokenizer is not None
    source=io.BytesIO(data) if encode else None
    coder=RangeEncoder() if encode else RangeDecoder(data)
    output=bytearray()
    operations=io.BytesIO(zlib.decompress(packed_operations))
    with fixed_frame.open_model() as model:
        tokens_by_first={}
        singles={}
        for idx,piece in enumerate(model.pieces):
            tokens_by_first.setdefault(piece[0],[]).append((piece,idx))
            if len(piece)==1:singles[piece[0]]=idx
        for candidates in tokens_by_first.values():candidates.sort(key=lambda candidate:(-len(candidate[0]),candidate[1]))
        while operations.tell()<len(operations.getbuffer()):
            operation=read_number(operations);length=operation>>1
            if operation&1:
                offset=read_number(operations)
                copied=previous[offset:offset+length]
                if len(copied)!=length:raise ValueError("Copy extends beyond previous bulletin")
                output.extend(copied);continue
            prefix=bytes(output[-96:]); borrowed=[];i=0
            while i<len(prefix):
                for piece,ident in tokens_by_first[prefix[i]]:
                    if prefix.startswith(piece,i):
                        borrowed.append(ident);i+=len(piece);break
                else:raise ValueError("A byte is missing from the vocabulary")
            row=model.probabilities(0,3)
            position=0
            for ident in borrowed[-32:]:
                position+=1;row=model.probabilities(position,ident)
            if encode:
                span=source.read(length)
                if len(span)!=length:raise ValueError("Truncated inserted span")
                try:ids=tokenizer.encode(span.decode("utf8"),add_special_tokens=False).ids
                except UnicodeDecodeError:ids=[]
                if not ids or b"".join(model.pieces[t] for t in ids)!=span:ids=[singles[x] for x in span]
                for ident in ids:
                    coder.encode(row[ident],row[ident+1]-row[ident],fixed_frame.TOTAL)
                    position+=1;row=model.probabilities(position,ident)
                output.extend(span)
            else:
                end=len(output)+length
                while len(output)<end:
                    ident=bisect.bisect_right(row,coder.decode_value(fixed_frame.TOTAL))-1
                    coder.update(row[ident],row[ident+1]-row[ident],fixed_frame.TOTAL)
                    output.extend(model.pieces[ident])
                    position+=1;row=model.probabilities(position,ident)
                if len(output)!=end:raise ValueError("Decoded token crosses the inserted span")
    if encode and source.read():raise ValueError("Unconsumed literal bytes")
    return coder.finish() if encode else bytes(output)
