"""Verify repeated physical frames and report a paired 95% office bootstrap for the registered primary metric."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_repetitions(paths):
    documents = [json.loads(Path(path).read_bytes()) for path in paths]
    fields = (
        "files_sha256",
        "panel_sha256",
        "bulletins",
        "roundtrips_verified",
        "raw_bytes",
        "frame_bytes",
        "records",
        "first_delivery_bytes",
        "decoder_sha256",
        "decoder_bytes",
    )
    first = documents[0]
    if len(documents) != 3 or len({doc["seed"] for doc in documents}) != 3:
        raise ValueError("Three independently seeded scorer invocations are required")
    for doc in documents:
        if any(doc[key] != first[key] for key in fields) or doc[
            "roundtrips_verified"
        ] != len(doc["records"]):
            raise ValueError(
                "Physical encoder or decoder outputs changed across repeated invocations"
            )
    return first, [doc["elapsed_seconds"] for doc in documents]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", nargs=3, required=True)
    parser.add_argument("--trained", nargs=3, required=True)
    args = parser.parse_args()
    original, base_times = load_repetitions(args.base)
    trained, trained_times = load_repetitions(args.trained)
    if (
        original["panel_sha256"] != trained["panel_sha256"]
        or original["raw_bytes"] != trained["raw_bytes"]
    ):
        raise ValueError("Checkpoint scores are on different panels")
    by_office = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for a, b in zip(original["records"], trained["records"], strict=True):
        if (a["office"], a["id"], a["sha256"]) != (b["office"], b["id"], b["sha256"]):
            raise ValueError("Bulletin identities differ")
        by_office[a["office"]] += [a["frame_bytes"], b["frame_bytes"]]
    counts = np.stack([by_office[key] for key in sorted(by_office)])
    rng = np.random.default_rng(42)
    selected = rng.integers(0, len(counts), size=(10000, len(counts)))
    totals = counts[selected].sum(axis=1)
    samples = (totals[:, 0] - totals[:, 1]) / totals[:, 0]
    interval = np.percentile(samples, [2.5, 97.5]).tolist()
    before, after = int(counts[:, 0].sum()), int(counts[:, 1].sum())
    report = {
        "metric": "independent_fixed_q8_frame_bytes",
        "bulletins": original["bulletins"],
        "offices": len(by_office),
        "raw_bytes": original["raw_bytes"],
        "base_frame_bytes": before,
        "trained_frame_bytes": after,
        "saved_frame_bytes": before - after,
        "relative_saving": (before - after) / before,
        "office_bootstrap_ci95": interval,
        "bootstrap_resamples": 10000,
        "bootstrap_seed": 42,
        "bootstrap_generator": "numpy.random.default_rng / PCG64",
        "base_decoder_bytes": original["decoder_bytes"],
        "trained_decoder_bytes": trained["decoder_bytes"],
        "base_first_delivery_bytes": original["first_delivery_bytes"],
        "trained_first_delivery_bytes": trained["first_delivery_bytes"],
        "base_elapsed_seconds": base_times,
        "trained_elapsed_seconds": trained_times,
        "base_weights_sha256": original["files_sha256"]["model.safetensors"],
        "trained_weights_sha256": trained["files_sha256"]["model.safetensors"],
        "panel_sha256": original["panel_sha256"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
