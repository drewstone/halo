"""Encode successive bulletins and verify each newly unpacked subscriber archive."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from receiver import frame, U32, ppmd, varint


HERE=Path(__file__).resolve().parent
ASSETS=None
ARMS={
    "zlib-only":("zlib",None), "zstd-patch":("zstd",None), "edits-deflate":("edits",None),
    "ppm-static-4m":("frozen-ppm","native-order10-4m"),"ppm-last":("dynamic-ppm",None),
    "ppm-last-plus-4m":("dynamic-ppm","native-order10-4m"),
    "pooled-no-model":("pool",None),"pooled-trained-q8":("pool","trained"),"pooled-pretrained-q8":("pool","pretrained"),
    "deflate-last":("deflate-last",None),
    "pooled-empty-ppm":("pooled-ppm",None),
    "pooled-plain1m-ppm":("pooled-ppm","native-order10-one-mib"),"pooled-plain4m-ppm":("pooled-ppm","native-order10-4m"),
    "ppm-last-plus-1m":("dynamic-ppm","native-order10-one-mib"),
    "pooled-trained-stack":("stack","trained"),"pooled-pretrained-stack":("stack","pretrained"),
    "xdelta3-vcdiff":("xdelta","none"),"xdelta3-lzma":("xdelta","lzma")}
digest=lambda data:hashlib.sha256(data).hexdigest()

def package(destination,arm):
    method,variant=ARMS[arm]
    members={"receiver.py":(HERE/"receiver.py").read_bytes()}
    if method=="xdelta":
        members["xdelta3"]=(ASSETS/"xdelta3").read_bytes()
        members["liblzma.so.5"]=(ASSETS/"liblzma.so.5").read_bytes()
    if method in {"pool","pooled-ppm","zstd","stack"}:
        members["zstd_decode"]=(ASSETS/"zstd_decode").read_bytes()
    if method in {"dynamic-ppm","frozen-ppm","pooled-ppm","stack"}:
        members["warm_ppmd"]=(ASSETS/"warm_ppmd").read_bytes()
        pad="native-order10-4m" if method=="stack" else variant
        if pad:
            if pad in ("native-order10-one-mib","native-order10-4m"):
                bank=(ASSETS/"weather.prior").read_bytes()
                members["seed"]=bank[:2**20] if pad.endswith("one-mib") else bank
            else:raise ValueError("Only the registered weather prefix is permitted")
    if method in {"pool","stack"} and variant:
        directory=ASSETS/(variant+"-model")
        members["context_model.py"]=(HERE/"context_model.py").read_bytes()
        for name in ["fixed_frame.py","rangecoder.py","model.q8","pieces.bin","libqwen.so"]:
            members[name]=(directory/name).read_bytes()
    with tarfile.open(destination,"w:xz",preset=9|lzma.PRESET_EXTREME,format=tarfile.USTAR_FORMAT) as tar:
        for name,data in sorted(members.items()):
            m=tarfile.TarInfo(name);m.size=len(data);m.mode=0o755 if name in ("warm_ppmd","zstd_decode","xdelta3") else 0o644
            tar.addfile(m,io.BytesIO(data))
    return {k:digest(v) for k,v in members.items()}


def blocks(previous,current):
    block=12
    loc={}
    for i in range(len(previous)-block+1):
        key=previous[i:i+block]
        matches=loc.setdefault(key,[])
        if len(matches)<12:matches.append(i)
    ops=bytearray();literals=bytearray();i=0;start=0
    while i<len(current):
        best=0; offset=0
        for ptr in loc.get(current[i:i+block],()):
            n=block
            while i+n+32<=len(current) and ptr+n+32<=len(previous) and current[i+n:i+n+32]==previous[ptr+n:ptr+n+32]:n+=32
            while i+n<len(current) and ptr+n<len(previous) and current[i+n]==previous[ptr+n]:n+=1
            if n>best:best=n;offset=ptr
        if best<block:
            i+=1
            continue
        if i>start:
            ops.extend(varint((i-start)*2));literals.extend(current[start:i])
        ops.extend(varint(best*2+1));ops.extend(varint(offset))
        i+=best;start=i
    if i>start:ops.extend(varint((i-start)*2));literals.extend(current[start:i])
    packed=zlib.compress(bytes(ops),9)
    return varint(len(packed))+packed,bytes(literals)


def qwen_literals(raw,variant):
    directory=ASSETS/(variant+"-model");sys.path.insert(0,str(directory))
    from fixed_frame import open_model,TOTAL
    import fixed_frame
    from rangecoder import RangeEncoder
    from tokenizers import Tokenizer
    fixed_frame.ROOT=directory
    tok=Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
    result=bytearray(varint(len(raw)))
    with open_model() as model:
        singles={p[0]:j for j,p in enumerate(model.pieces) if len(p)==1}
        for pos in range(0,len(raw),8192):
            buf=raw[pos:pos+8192]
            try:ids=tok.encode(buf.decode("utf8"),add_special_tokens=False).ids
            except UnicodeDecodeError:ids=[]
            if not ids or b"".join(model.pieces[j] for j in ids)!=buf:ids=[singles[b] for b in buf]
            enc=RangeEncoder();prior=3
            for i,symbol in enumerate(ids):
                cdf=model.probabilities(i,prior);enc.encode(cdf[symbol],cdf[symbol+1]-cdf[symbol],TOTAL);prior=symbol
            coded=enc.finish();result.extend(varint(len(buf))+varint(len(ids))+varint(len(coded))+coded)
    return bytes(result)


def zstd_patch(previous,current):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp);(f/"base").write_bytes(previous);(f/"current").write_bytes(current)
        return subprocess.run(["zstd","-q","-19","--patch-from="+str(f/"base"),"-c",f/"current"],capture_output=True,check=True).stdout


def xdelta_patch(previous,current,category):
    with tempfile.TemporaryDirectory() as tmp:
        ref=Path(tmp)/"previous";ref.write_bytes(previous)
        env={"PATH":"/usr/bin:/bin","LC_ALL":"C","LD_LIBRARY_PATH":str(ASSETS)}
        return subprocess.run([ASSETS/"xdelta3","-e","-9","-D","-A","-n","-S",category,"-c","-s",ref],input=current,
                              capture_output=True,env=env,check=True).stdout


def independent(i):
    index,group,previous,current,arm,root=i
    method,variant=ARMS[arm]
    start=time.monotonic();choices={}
    if previous is None:
        mode,body=b"S",zlib.compress(current,9);previous=b""
    elif method in {"frozen-ppm","dynamic-ppm"}:
        mode=b"F" if method=="frozen-ppm" else b"P"
        body=ppmd("encode",current,b"" if mode==b"F" else previous,root)
    elif method=="xdelta":mode,body=b"X",xdelta_patch(previous,current,variant)
    else:
        if method in {"zlib","pool","pooled-ppm","stack"}:choices[b"N"]=zlib.compress(current,9)
        if method in {"deflate-last","pool","pooled-ppm","stack"}:
            z=zlib.compressobj(level=9,zdict=previous[-32768:]);choices[b"H"]=z.compress(current)+z.flush()
        if method in {"zstd","pool","pooled-ppm","stack"}:choices[b"D"]=zstd_patch(previous,current)
        if method in {"edits","pool","pooled-ppm","stack"}:
            op,literals=blocks(previous,current)
            z=zlib.compressobj(level=9,zdict=previous[-32768:])
            choices[b"E"]=op+z.compress(literals)+z.flush()
            if method in {"pool","stack"} and variant:
                import context_model
                from receiver import read_number
                from tokenizers import Tokenizer
                choices[b"Q"]=op+qwen_literals(literals,variant)
                stream=io.BytesIO(op);op_len=read_number(stream);packed_ops=stream.read(op_len)
                tokenizer=Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
                choices[b"C"]=op+context_model.run(previous,packed_ops,literals,ASSETS/(variant+"-model"),tokenizer)
            if method in {"pooled-ppm","stack"}:choices[b"M"]=op+ppmd("encode",literals,previous,root)
        mode,body=min(choices.items(),key=lambda item:(len(item[1]),item[0]))
    wire=frame(group,mode,previous,current,body)
    return index,wire,mode.decode(),time.monotonic()-start,{k.decode():len(v) for k,v in choices.items()}


def measure(arm, rows, pairs, out, jobs):
    target=out/arm;target.mkdir()
    archive=target/"receiver.tar.xz";members=package(archive,arm)
    sender=target/"sender";sender.mkdir()
    with tarfile.open(archive) as tf:tf.extractall(sender,filter="data")
    t=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs,mp_context=multiprocessing.get_context("fork")) as e:
        result=list(e.map(independent,[(i,r["group"],p,n,arm,sender) for i,(r,(p,n)) in enumerate(zip(rows,pairs,strict=True))],chunksize=1))
    enc_wall=time.monotonic()-t
    wire=b"".join(w for _,w,_,_,_ in result);(target/"updates.bin").write_bytes(wire)
    t=time.monotonic()
    def decode_office(group):
        indexed=[(i,w) for i,w,_,_,_ in result if rows[i]["group"]==group]
        input_records=b"".join(w for i,w in indexed)
        process=subprocess.run(["/usr/bin/python3","-IS",decoder/"receiver.py"],input=input_records,capture_output=True,cwd=decoder,
                               env={"PATH":"/usr/bin:/bin","LC_ALL":"C"},check=False)
        if process.returncode:raise RuntimeError(process.stderr.decode()[-1600:])
        received=io.BytesIO(process.stdout)
        found=[]
        for i,_ in indexed:
            length=U32.unpack(received.read(4))[0];found.append((i,received.read(length)))
        if received.read():raise ValueError("Extra decoded bulletin")
        return found
    with tempfile.TemporaryDirectory() as temporary:
        decoder=Path(temporary)
        with tarfile.open(archive) as tf:tf.extractall(decoder,filter="data")
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as subscribers:
            returned={i:raw for office_rows in subscribers.map(decode_office, sorted({r["group"] for r in rows})) for i,raw in office_rows}
    dec_wall=time.monotonic()-t;details=[]
    for (i,w,mode,seconds,choices),r,(old,new) in zip(result,rows,pairs,strict=True):
        raw=returned[i]
        if raw!=new or digest(raw)!=r["sha256"]:raise ValueError("Lossless check failed")
        details.append({"forecast_id":Path(r["path"]).stem,"office":r["group"],"kind":"seed" if old is None else "revision",
                    "prior_sha256":digest(old) if old is not None else None,"target_sha256":digest(new),"raw_bytes":len(new),
                    "mode":mode,"frame_bytes":len(w),"frame_sha256":digest(w),"restored_sha256":digest(raw),
                    "charged_header_bytes":20,"actual_body_bytes_considered":choices,"encoder_worker_seconds":seconds})
    assert len(returned)==len(rows)
    (target/"per-message.jsonl").write_text("".join(json.dumps(v,sort_keys=True)+"\n" for v in details))
    seeds=[v for v in details if v["kind"]=="seed"];revisions=[v for v in details if v["kind"]=="revision"]
    count=lambda rr:sum(x["frame_bytes"] for x in rr)
    receipt={"arm":arm,"cases":len(rows),"exact_decodes":len(details),"seeds":len(seeds),"revisions":len(revisions),
             "receiver_bytes":archive.stat().st_size,"receiver_sha256":digest(archive.read_bytes()),"receiver_members_sha256":members,
             "initial_seed_frame_bytes":count(seeds),"revision_frame_bytes":count(revisions),"total_frames_bytes":len(wire),
             "one_install_total_bytes":len(wire)+archive.stat().st_size,"source_bytes":sum(len(n) for _,n in pairs),
             "revision_source_bytes":sum(len(n) for o,n in pairs if o is not None),
             "wire_sha256":digest(wire),"per_message_sha256":digest((target/"per-message.jsonl").read_bytes()),
             "parallel_encode_wall_seconds":enc_wall,"parallel_office_streams_unpack_and_decode_wall_seconds":dec_wall,"maximum_parallel_offices":jobs,
             "revision_modes":{m:sum(x["mode"]==m for x in revisions) for m in sorted({x["mode"] for x in revisions})}}
    (target/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:receipt[k] for k in ["arm","cases","receiver_bytes","initial_seed_frame_bytes","revision_frame_bytes","one_install_total_bytes","revision_modes"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    frozen=json.loads((HERE/"protocol.json").read_bytes())
    default_arms=list(dict.fromkeys([frozen["primary"],*frozen["attribution_baselines"],*frozen["direct_secondary"],*frozen["classical_comparators"]]))
    parser.add_argument("manifest",type=Path);parser.add_argument("output",type=Path);parser.add_argument("--arms",nargs="+",choices=ARMS,default=default_arms)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=4);args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    ASSETS=args.assets.resolve()
    rows=[json.loads(x) for x in args.manifest.read_bytes().splitlines()];cache={};pairs=[]
    for row in rows:
        raw=(args.manifest.parent/row["path"]).read_bytes()
        if digest(raw)!=row["sha256"]:raise ValueError("Source SHA mismatch")
        office=row["group"];pairs.append((cache.get(office),raw));cache[office]=raw
    for arm in args.arms:measure(arm,rows,pairs,args.output,args.jobs)
