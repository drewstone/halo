"""Describe installations and traffic for the measured update mix after its shared startup seed."""

import json
import math
import sys
from pathlib import Path


def analyze(results):
    arms = results["arms"]
    candidates = ("pooled-trained-stack", "pooled-trained-q8")
    classical = json.loads((Path(__file__).resolve().parent / "protocol.json").read_bytes())["classical_comparators"]
    all_rows = []
    for candidate in candidates:
        a = arms[candidate]
        for control in classical:
            b = arms[control]
            assert a["revisions"] == b["revisions"] and a["initial_seed_frame_bytes"] == b["initial_seed_frame_bytes"]
            upfront = a["receiver_bytes"] - b["receiver_bytes"]
            saved = b["revision_frame_bytes"] - a["revision_frame_bytes"]
            if saved > 0:
                # Strictly fewer bytes, integer number of further comparable revisions.
                crossing = max(0, math.floor(upfront * a["revisions"] / saved) + 1) if upfront >= 0 else 0
            else:
                crossing = None
            all_rows.append(
                {
                    "trained_receiver": candidate,
                    "conventional_receiver": control,
                    "installation_extra_bytes": upfront,
                    "reference_minus_trained_update_bytes": saved,
                    "mean_bytes_saved_per_update": saved / a["revisions"],
                    "observed_update_count": a["revisions"],
                    "first_strict_saving_at_observed_mean_update_count": crossing,
                }
            )
    aggregate = {}
    for name in candidates:
        group = [row for row in all_rows if row["trained_receiver"] == name]
        aggregate[name] = (
            max(r["first_strict_saving_at_observed_mean_update_count"] for r in group)
            if all(r["first_strict_saving_at_observed_mean_update_count"] is not None for r in group)
            else None
        )
    return {
        "assumption": "Same observed average bytes per update, each complete receiver installed once, and the same fixed initial office seeds. Projected threshold is descriptive, not a measured deployment beyond this sample. A null threshold means a non-improving marginal update size for this comparison.",
        "comparisons": all_rows,
        "first_strict_saving_vs_every_conventional_at_observed_mean_updates": aggregate,
    }


if __name__ == "__main__":
    result = analyze(json.loads(Path(sys.argv[1]).read_bytes()))
    Path(sys.argv[2]).write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
