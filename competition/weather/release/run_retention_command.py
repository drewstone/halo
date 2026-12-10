"""Print one paired command for the CPU forecast codec and the separate TinyStories retention measurement."""

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

STORY_SHA = "7d6f434231465de5adf54fc9e5e9d86e8b8779e822cc7ef2f20f9bdc52166406"
DATA_SHA = "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"
DATA_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/validation-00000-of-00001-869c898b519ad725.parquet"
)

# The two scorers are verified separately. Keep the existing CPU wire command intact.
BOOT = """import hashlib, json, os, pathlib, shutil, subprocess, sys, tempfile, urllib.request
import torch
from huggingface_hub import snapshot_download
wire, trained, base, scorer, scorer_hash, validation, validation_hash, device = sys.argv[1:]
if device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("Story retention requires a visible CUDA device for this command")
gpu = None
if device == "cuda":
    prop = torch.cuda.get_device_properties(0)
    gpu = {"name": prop.name, "memory_bytes": prop.total_memory, "compute_capability": [prop.major, prop.minor],
           "pytorch": str(torch.__version__), "cuda_runtime": torch.version.cuda}
def fetch(source, digest, target):
    with urllib.request.urlopen(source, timeout=120) as inp, target.open("wb") as out:
        shutil.copyfileobj(inp, out)
    with target.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != digest:
            raise ValueError("Supplemental artifact checksum mismatch")
def model_path(spec):
    local = pathlib.Path(spec)
    if local.is_dir():
        return local.resolve()
    name, _, revision = spec.rpartition("@")
    return pathlib.Path(snapshot_download(name, revision=revision, token=False,
        allow_patterns=["config.json","tokenizer.json","model.safetensors","tokenizer_config.json","generation_config.json"]))
env = dict(os.environ, PYTHON=sys.executable, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
           WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
env.pop("BASH_ENV", None)
with tempfile.TemporaryDirectory(prefix="weather-paired-retention-") as temp:
    work = pathlib.Path(temp)
    code, parquet = work / "story_loss.py", work / "validation.parquet"
    fetch(scorer, scorer_hash, code)
    fetch(validation, validation_hash, parquet)
    result = json.loads(subprocess.check_output(["bash", "--noprofile", "--norc", "-ceu", wire], cwd=work, env=env, text=True))
    stories = {}
    for arm, spec in (("base",base),("trained",trained)):
        command = [sys.executable, "-B", str(code), str(model_path(spec)), str(parquet), "--device", device]
        sample = json.loads(subprocess.check_output(command, cwd=work, env=env, text=True))
        if sample["device"] != device or sample["weights_sha256"] != result[arm]["files_sha256"]["model.safetensors"]:
            raise ValueError("Story and wire model or device mismatch")
        if sample["validation_sha256"] != validation_hash or sample["stories"] != 100 or sample["tokens_scored"] != 21121:
            raise ValueError("Story measurement used different inputs or token counts")
        if gpu is not None and sample["gpu"] != gpu["name"]:
            raise ValueError("Reported story GPU differs from the visible CUDA device")
        stories[arm] = sample
    stories["delta_nats_per_token"] = stories["trained"]["nats_per_token"] - stories["base"]["nats_per_token"]
    stories["cuda_hardware"] = gpu
    result["wire_device"] = "cpu"
    result["story_retention"] = stories
    sys.stdout.write(json.dumps(result,separators=(",",":")) + "\\n")
"""


def local_url(address):
    url = urlsplit(address)
    return url.scheme == "file" or (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Frozen weather scorer archive address")
    parser.add_argument("--sha256", required=True, help="SHA-256 of the weather scorer")
    parser.add_argument("--story-url", required=True, help="Immutable URL for the accompanying story_loss.py")
    parser.add_argument(
        "--validation-url", default=DATA_URL, help="Pinned public Parquet, or its byte-identical local copy"
    )
    parser.add_argument("--model", required=True, help="Trained model at a fixed Hub revision or a local directory")
    parser.add_argument(
        "--compare-with", required=True, help="Pretrained model at a fixed Hub revision or a local directory"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Device for story inference only")
    args = parser.parse_args()
    if not local_url(args.story_url):
        parsed = urlsplit(args.story_url)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "huggingface.co"
            or not re.fullmatch(r"/datasets/[\w.-]+/[\w.-]+/resolve/[a-f0-9]{40}/[\w./-]+", parsed.path)
        ):
            parser.error("The supplemental scorer needs an immutable public Hub dataset URL or local staging URL")
    if args.validation_url != DATA_URL and not local_url(args.validation_url):
        parser.error("Use the pinned public TinyStories Parquet or stage its byte-identical local copy")
    wire = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).with_name("run_command.py")),
            "--url",
            args.url,
            "--sha256",
            args.sha256,
            "--model",
            args.model,
            "--compare-with",
            args.compare_with,
            "--workers",
            str(args.workers),
        ],
        text=True,
    ).strip()
    fields = (
        "-B",
        "-c",
        "exec(" + repr(BOOT) + ")",
        wire,
        args.model,
        args.compare_with,
        args.story_url,
        STORY_SHA,
        args.validation_url,
        DATA_SHA,
        args.device,
    )
    sys.stdout.write('"${PYTHON:-python3}" ' + shlex.join(fields) + "\n")


if __name__ == "__main__":
    main()
