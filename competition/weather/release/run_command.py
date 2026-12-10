"""Print a portable judge command pinned to a published or locally staged scorer."""

import argparse
import re
import shlex
import sys
from urllib.parse import urlsplit

# Inline bootstrap deliberately uses only the Python standard library present
# at the competition base commit. It extracts only a fixed set of regular files.
BOOT = """import gzip, hashlib, io, os, pathlib, subprocess, sys, tarfile, tempfile, urllib.request
url, expected, model, workers, seed = sys.argv[1:]
source = urllib.request.urlopen(url, timeout=90).read()
if hashlib.sha256(source).hexdigest() != expected:
    raise ValueError("Scorer archive checksum mismatch")
names = {"LICENSE","build_decoder.py","export.py","fixed_frame.py","fixed_qwen.c","rangecoder.py","score.py","panel.jsonl.gz"}
with tempfile.TemporaryDirectory(prefix="halo-forecast-") as tmp, tarfile.open(fileobj=io.BytesIO(source), mode="r:gz") as archive:
    members = archive.getmembers()
    if len(members) != len(names) or {m.name for m in members} != names or not all(m.isfile() for m in members):
        raise ValueError("Unexpected scorer archive member")
    for member in members:
        (pathlib.Path(tmp) / member.name).write_bytes(archive.extractfile(member).read())
    env = dict(os.environ, PYTHONHASHSEED=seed, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", WANDB_MODE="disabled", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    subprocess.run([sys.executable, "-B", "score.py", model, "--workers", workers, "--seed", seed], cwd=tmp, env=env, check=True)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--model",
        help="Optional immutable model spec or absolute local directory. By default the emitted command reads MODEL.",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=3)
    args = parser.parse_args()
    url = urlsplit(args.url)
    if (
        url.scheme not in ("https", "file", "http")
        or url.scheme == "http"
        and url.hostname not in {"127.0.0.1", "localhost"}
    ):
        raise ValueError("Expected an HTTPS destination or a local test URL")
    if url.scheme == "https" and not re.fullmatch(
        r"/datasets/[\w.-]+/[\w.-]+/resolve/[a-f0-9]{40}/[\w./-]+", url.path
    ):
        raise ValueError("The public dataset URL must pin a 40-hex revision")
    if not re.fullmatch("[a-f0-9]{64}", args.sha256):
        raise ValueError("Invalid scorer archive SHA-256")
    code = "exec(" + repr(BOOT) + ")"
    model = (
        shlex.quote(args.model)
        if args.model
        else '"${MODEL:?set MODEL to a checkpoint directory or owner/name@commit}"'
    )
    sys.stdout.write(
        " ".join(
            [
                '"${PYTHON:-python3}"',
                "-B",
                "-c",
                shlex.quote(code),
                shlex.quote(args.url),
                args.sha256,
                model,
                str(args.workers),
                '"${SEED:-42}"',
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
