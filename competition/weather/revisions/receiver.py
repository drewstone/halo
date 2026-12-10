"""NOAA revision receiver for a CPython 3.12+ x86-64 Linux subscriber."""
import bisect
import io
import os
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
    return zlib.crc32(data) & 0xffffffff


def varint(number):
    result = bytearray()
    while number >= 128:
        result.append((number & 127) | 128)
        number >>= 7
    result.append(number)
    return bytes(result)


def read_number(stream):
    result = 0
    for shift in range(0, 63, 7):
        raw = stream.read(1)
        if not raw:
            raise ValueError("Truncated number")
        byte = raw[0]
        result |= (byte & 127) << shift
        if byte < 128:
            return result
    raise ValueError("Oversized number")


def frame(office, mode, previous, current, data):
    header = HEADER.pack(office.encode("ascii"), mode, crc(previous), crc(current), len(current))
    return U32.pack(len(header)+len(data)) + header + data


def call_native(argv, source):
    wire = subprocess.run(argv, input=U32.pack(len(source))+source, capture_output=True, check=True).stdout
    if len(wire) < 4 or U32.unpack_from(wire)[0] != len(wire)-4:
        raise ValueError("Native codec returned an invalid frame")
    return wire[4:]


def ppmd(mode, source, previous, root=ROOT):
    with tempfile.TemporaryDirectory() as tmp:
        seed = Path(tmp)/"dictionary"
        static = (root/"seed").read_bytes() if (root/"seed").exists() else b""
        seed.write_bytes(static+previous)
        return call_native([root/"warm_ppmd",mode,"10",seed],source)


def delta_zstd(source, previous):
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp)/"previous"
        ref.write_bytes(previous)
        return call_native([ROOT/"zstd_decode", ref],source)


def xdelta_decode(source, previous):
    with tempfile.TemporaryDirectory() as tmp:
        reference=Path(tmp)/"previous";reference.write_bytes(previous)
        env={"PATH":"/usr/bin:/bin","LC_ALL":"C","LD_LIBRARY_PATH":str(ROOT)}
        return subprocess.run([ROOT/"xdelta3","-d","-D","-R","-c","-s",reference],input=source,capture_output=True,env=env,check=True).stdout


def decode_literals(data):
    sys.path.insert(0,str(ROOT))
    from fixed_frame import open_model, TOTAL
    from rangecoder import RangeDecoder
    inp = io.BytesIO(data)
    raw_length = read_number(inp)
    parts = bytearray()
    with open_model() as model:
        while len(parts) < raw_length:
            block_length = read_number(inp)
            token_count = read_number(inp)
            wire_length = read_number(inp)
            if not 0 < token_count <= block_length <= min(8192,raw_length-len(parts)):
                raise ValueError("Invalid literal block")
            coded = inp.read(wire_length)
            if len(coded) != wire_length:
                raise ValueError("Truncated literal block")
            dec=RangeDecoder(coded)
            before = len(parts)
            previous = 3
            for i in range(token_count):
                row=model.probabilities(i,previous)
                token=bisect.bisect_right(row,dec.decode_value(TOTAL))-1
                dec.update(row[token],row[token+1]-row[token],TOTAL)
                parts.extend(model.pieces[token])
                previous=token
            if len(parts)-before != block_length:
                raise ValueError("Wrong length on literal block")
    if inp.read():
        raise ValueError("Trailing literal data")
    return parts


def edit_patch(previous, body, mode):
    wire=io.BytesIO(body)
    op_length=read_number(wire)
    ops=io.BytesIO(zlib.decompress(wire.read(op_length)))
    if mode==b"Q":
        literals=io.BytesIO(decode_literals(wire.read()))
    elif mode==b"M":
        literals=io.BytesIO(ppmd("decode",wire.read(),previous))
    else:
        state=zlib.decompressobj(zdict=previous[-32768:])
        literals=io.BytesIO(state.decompress(wire.read())+state.flush())
    result=bytearray()
    while ops.tell()<len(ops.getbuffer()):
        code = read_number(ops)
        length=code>>1
        if code%2:
            offset=read_number(ops)
            raw=previous[offset:offset+length]
        else:
            raw=literals.read(length)
        if len(raw)!=length:
            raise ValueError("Truncated copy or literals")
        result.extend(raw)
    if literals.read():
        raise ValueError("Unused literals")
    return bytes(result)


def decode(record, previous):
    if len(record) < 4+HEADER.size or len(record)-4 != U32.unpack_from(record)[0]:
        raise ValueError("Invalid envelope")
    office, mode, prior_crc, target_crc, rawlen = HEADER.unpack_from(record,4)
    if crc(previous)!=prior_crc:
        raise ValueError("Wrong reference bulletin")
    body=record[4+HEADER.size:]
    if mode in (b"S", b"N"):
        result=zlib.decompress(body)
    elif mode==b"D": result=delta_zstd(body,previous)
    elif mode==b"X": result=xdelta_decode(body,previous)
    elif mode in (b"E",b"Q",b"M"): result=edit_patch(previous,body,mode)
    elif mode==b"C":
        sys.path.insert(0,str(ROOT))
        import context_model
        stream=io.BytesIO(body);op_length=read_number(stream)
        ops=stream.read(op_length);result=context_model.run(previous,ops,stream.read(),ROOT)
    elif mode==b"H":
        state=zlib.decompressobj(zdict=previous[-32768:])
        result=state.decompress(body)+state.flush()
    elif mode==b"P": result=ppmd("decode",body,previous)
    elif mode==b"F": result=ppmd("decode",body,b"")
    else: raise ValueError("Unknown revision codec")
    if len(result)!=rawlen or crc(result)!=target_crc:
        raise ValueError("Corrupt bulletin")
    return office.decode("ascii"),result


if __name__=="__main__":
    # One independent receiver process, no source-path access, consumes complete framed stream.
    offices={}
    while prefix:=sys.stdin.buffer.read(4):
        if len(prefix)!=4: raise ValueError("Short prefix")
        n=U32.unpack(prefix)[0]
        record=prefix+sys.stdin.buffer.read(n)
        office=HEADER.unpack_from(record,4)[0].decode("ascii")
        got,value=decode(record,offices.get(office,b""))
        offices[got]=value
        sys.stdout.buffer.write(U32.pack(len(value))+value)
