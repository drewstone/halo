"""Prepare charged revision receiver files from public weather and matched integer checkpoints."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request


ROOT=Path(__file__).resolve().parent
hash_bytes=lambda buf:hashlib.sha256(buf).hexdigest()
BASE_URL="https://raw.githubusercontent.com/ip7z/7zip/d3296e39e1f1f92c7b41c0c3848e65640428d42d/C/"
WEATHER_SHA="1120e29d83f88c9a40e53b0ed4cb7b605d000fa62ec74d493cbb06fca7861025"
NAMES=("fixed_frame.py","rangecoder.py","pieces.bin","libqwen.so","model.q8")


def model(src,directory):
    directory.mkdir(exist_ok=True)
    if src.is_dir() and (src/"decoder.tar.xz").is_file():src=src/"decoder.tar.xz"
    if src.is_file():
        with tarfile.open(src) as arc:
            index={v.name:v for v in arc if v.isfile()}
            for name in NAMES:
                data=arc.extractfile(index[name]).read()
                (directory/name).write_bytes(data)
    else:
        for name in NAMES:shutil.copyfile(src/name,directory/name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--stock-q8",type=Path)
    p.add_argument("--trained-q8",type=Path)
    p.add_argument("--tokenizer",type=Path)
    p.add_argument("--weather-prior",type=Path,default=ROOT/"native/weather-prior.raw.xz")
    p.add_argument("--native-ppmd",type=Path)
    p.add_argument("--native-zstd",type=Path)
    p.add_argument("--xdelta3",type=Path)
    p.add_argument("--liblzma",type=Path,default=Path("/usr/lib/x86_64-linux-gnu/liblzma.so.5"))
    p.add_argument("--sdk",type=Path)
    p.add_argument("--libzstd",type=Path,default=Path("/usr/lib/x86_64-linux-gnu/libzstd.a"))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.stock_q8:model(a.stock_q8,a.output/"pretrained-model")
    if a.trained_q8:model(a.trained_q8,a.output/"trained-model")
    if a.tokenizer:shutil.copyfile(a.tokenizer,a.output/"tokenizer.json")
    data=a.weather_prior.read_bytes()
    if a.weather_prior.suffix==".xz":data=lzma.decompress(data)
    if len(data)!=4194304 or hash_bytes(data)!=WEATHER_SHA:raise ValueError("Weather prior differs from its recorded sources")
    (a.output/"weather.prior").write_bytes(data)
    native=a.output/"warm_ppmd"
    if a.native_ppmd:shutil.copyfile(a.native_ppmd,native)
    else:
        sdk=a.sdk or a.output/"7zip";sdk.mkdir(exist_ok=True)
        hashes=json.loads((ROOT/"native/upstream-source-hashes.json").read_bytes())
        for name,checksum in hashes.items():
            f=sdk/name
            if not f.is_file():
                with urllib.request.urlopen(BASE_URL+name,timeout=40) as res:f.write_bytes(res.read())
            if hash_bytes(f.read_bytes())!=checksum:raise ValueError("Pinned library source differs: "+name)
        subprocess.run(["cc","-O3","-I",sdk,ROOT/"native/warm_ppmd.c",*[sdk/x for x in ("Ppmd7.c","Ppmd7Enc.c","Ppmd7Dec.c")],"-o",native],check=True)
    native.chmod(0o755)
    z=a.output/"zstd_decode"
    if a.native_zstd:shutil.copyfile(a.native_zstd,z)
    else:subprocess.run(["cc","-O3","-s",ROOT/"native/zstd_decode.c",a.libzstd,"-pthread","-o",z],check=True)
    z.chmod(0o755)
    if a.xdelta3:
        x=a.output/"xdelta3";shutil.copyfile(a.xdelta3,x);x.chmod(0o755)
        shutil.copyfile(a.liblzma,a.output/"liblzma.so.5")
    inputs={str(f.relative_to(a.output)):hash_bytes(f.read_bytes()) for f in sorted(a.output.rglob("*")) if f.is_file() and f.name!="input-sha256.json"}
    (a.output/"input-sha256.json").write_text(json.dumps(inputs,sort_keys=True,indent=2)+"\n")
