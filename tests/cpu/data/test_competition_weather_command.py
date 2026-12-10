"""Check the base-compatible two-checkpoint command and its physical accounting."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

import pytest

from competition.weather.release import run_command

FAKE = b"""import json, os, sys
trained = sys.argv[1].endswith("trained")
size = 3 if trained else 5
raw = {"id": "one", "office": "CITY", "sha256": "a", "raw_bytes": 10}
if trained and os.getenv("MISMATCH"):
    raw["sha256"] = "b"
result = {"metric": "example", "panel_sha256": "same", "roundtrips_verified": 1,
          "frame_bytes": size, "decoder_bytes": 10, "first_delivery_bytes": size + 10,
          "records": [dict(raw,frame_bytes=size)]}
sys.stdout.write(json.dumps(result))
"""


def test_paired_literal_scores_both_models_and_rejects_mismatched_forecasts(tmp_path):
    archive = tmp_path / "judge.tar.gz"
    names = (
        "LICENSE",
        "build_decoder.py",
        "export.py",
        "fixed_frame.py",
        "fixed_qwen.c",
        "rangecoder.py",
        "panel.jsonl.gz",
    )
    with tarfile.open(archive, "w:gz") as stream:
        for name in [*names, "score.py"]:
            payload = FAKE if name == "score.py" else b""
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            stream.addfile(info, io.BytesIO(payload))
    base = str(tmp_path / "base")
    trained = str(tmp_path / "trained")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    command = subprocess.check_output(
        [
            sys.executable,
            run_command.__file__,
            "--url",
            archive.as_uri(),
            "--sha256",
            digest,
            "--model",
            trained,
            "--compare-with",
            base,
        ],
        text=True,
    )
    assert "${MODEL" not in command
    env = {k: v for k, v in os.environ.items() if k != "MODEL"}
    env["PYTHON"] = sys.executable
    result = json.loads(subprocess.check_output(["bash", "-ceu", command], cwd=tmp_path, env=env, text=True))
    assert (result["base"]["frame_bytes"], result["trained"]["frame_bytes"]) == (5, 3)
    assert result["saved_frame_bytes"] == result["saved_first_delivery_bytes"] == 2
    assert result["relative_saving"] == 0.4
    failed = subprocess.run(
        ["bash", "-ceu", command],
        cwd=tmp_path,
        env={**env, "MISMATCH": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert failed.returncode and "Different bulletin identities" in failed.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
