"""Print a portable one-model or paired judge command pinned to a published or locally staged scorer."""

import argparse
import re
import shlex
import sys
from pathlib import PurePath
from urllib.parse import urlsplit

# The standard-library bootstrap runs even at an unmodified Halo base commit.
# The scorer and its frozen data are extracted once in both modes.
IMPORTS = "import gzip, hashlib, io, os, pathlib, subprocess, sys, tarfile, tempfile, urllib.request\n"
UNPACK = """source = urllib.request.urlopen(url, timeout=90).read()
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
"""
SINGLE = (
    IMPORTS
    + "url, expected, model, workers, seed = sys.argv[1:]\n"
    + UNPACK
    + """    subprocess.run([sys.executable, "-B", "score.py", model, "--workers", workers, "--seed", seed], cwd=tmp, env=env, check=True)
"""
)
PAIR = (
    IMPORTS
    + "import json\nurl, expected, model, base_model, workers, seed = sys.argv[1:]\n"
    + UNPACK
    + """    def measure(checkpoint):
        command = [sys.executable, "-B", "score.py", checkpoint, "--workers", workers, "--seed", seed]
        output = subprocess.check_output(command, cwd=tmp, env=env, text=True)
        result = json.loads(output)
        rows = result["records"]
        if result["roundtrips_verified"] != len(rows) or not rows:
            raise ValueError("Incomplete exact round trips")
        if result["frame_bytes"] != sum(row["frame_bytes"] for row in rows):
            raise ValueError("Frame lengths do not match the aggregate")
        if result["first_delivery_bytes"] != result["frame_bytes"] + result["decoder_bytes"]:
            raise ValueError("Decoder and frame lengths do not match first-delivery cost")
        return result
    trained = measure(model)
    base = measure(base_model)
    keys = ("id", "office", "sha256", "raw_bytes")
    identities = lambda result: [tuple(row[key] for key in keys) for row in result["records"]]
    if base["panel_sha256"] != trained["panel_sha256"] or identities(base) != identities(trained):
        raise ValueError("Different bulletin identities for the two checkpoints")
    saved = base["frame_bytes"] - trained["frame_bytes"]
    result = {"metric": base["metric"], "seed": int(seed), "base": base, "trained": trained,
              "base_frame_bytes": base["frame_bytes"], "trained_frame_bytes": trained["frame_bytes"],
              "saved_frame_bytes": saved, "relative_saving": saved / base["frame_bytes"],
              "base_first_delivery_bytes": base["first_delivery_bytes"],
              "trained_first_delivery_bytes": trained["first_delivery_bytes"],
              "saved_first_delivery_bytes": base["first_delivery_bytes"] - trained["first_delivery_bytes"]}
    sys.stdout.write(json.dumps(result, separators=(",", ":")) + "\\n")
"""
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--model",
        help="Trained checkpoint as a pinned Hub ID or absolute local directory. Single-model mode also accepts MODEL.",
    )
    parser.add_argument("--compare-with", metavar="BASE", help="Also score this pinned base in the same invocation.")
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
    if args.compare_with:
        if not args.model:
            parser.error("--compare-with requires an explicit --model")
        for spec in (args.model, args.compare_with):
            pinned = re.fullmatch(r"[\w.-]+/[\w.-]+@[a-f0-9]{40}", spec)
            if not pinned and (url.scheme == "https" or not PurePath(spec).is_absolute()):
                parser.error("Paired scores require pinned Hub revisions or absolute local paths for offline runs")
    code = "exec(" + repr(PAIR if args.compare_with else SINGLE) + ")"
    models = [
        shlex.quote(args.model)
        if args.model
        else '"${MODEL:?set MODEL to a checkpoint directory or owner/name@commit}"'
    ]
    if args.compare_with:
        models.append(shlex.quote(args.compare_with))
    sys.stdout.write(
        " ".join(
            [
                '"${PYTHON:-python3}"',
                "-B",
                "-c",
                shlex.quote(code),
                shlex.quote(args.url),
                args.sha256,
                *models,
                str(args.workers),
                '"${SEED:-42}"',
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
