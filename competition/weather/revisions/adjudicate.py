"""Verify every frame receipt and test the precommitted held-out comparisons."""

import argparse
import collections
import csv
import hashlib
import io
import json
import random
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def load_json(path):
    return json.loads(path.read_bytes())


def comparison(arms, challenger, reference):
    totals = collections.defaultdict(int)
    by_message = []
    for left, right in zip(arms[challenger], arms[reference], strict=True):
        assert left["forecast_id"] == right["forecast_id"] and left["target_sha256"] == right["target_sha256"]
        if left["kind"] == "seed":
            continue
        change = right["frame_bytes"] - left["frame_bytes"]
        totals[left["office"]] += change
        by_message.append(change)
    values = [totals[k] for k in sorted(totals)]
    rng = random.Random(42)
    boot = sorted(sum(rng.choices(values, k=len(values))) for _ in range(10000))

    def quantile(percent):
        frac = (len(boot) - 1) * percent
        lo = int(frac)
        return boot[lo] + (frac - lo) * (boot[min(lo + 1, len(boot) - 1)] - boot[lo])

    return {
        "challenger": challenger,
        "reference": reference,
        "reference_minus_challenger_revision_bytes": sum(values),
        "office_positive": sum(v > 0 for v in values),
        "office_negative": sum(v < 0 for v in values),
        "office_ties": sum(v == 0 for v in values),
        "mean_bytes_saved_per_revision": mean(by_message),
        "forecast_positive": sum(v > 0 for v in by_message),
        "forecast_negative": sum(v < 0 for v in by_message),
        "forecast_ties": sum(v == 0 for v in by_message),
        "office_cluster_ci_95_total_revision_bytes": [quantile(0.025), quantile(0.975)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = load_json(HERE / "protocol.json")
    manifest = load_rows(args.manifest)
    expected = list(
        dict.fromkeys(
            [
                protocol["primary"],
                *protocol["attribution_baselines"],
                *protocol["direct_secondary"],
                *protocol["classical_comparators"],
            ]
        )
    )
    receipts = {}
    cases = {}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "frames.csv").open("w", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(
            [
                "arm",
                "office",
                "forecast_id",
                "role",
                "prior_sha256",
                "source_sha256",
                "frame_bytes",
                "frame_sha256",
                "restored_sha256",
                "mode",
            ]
        )
        for arm in expected:
            arm_directory = args.run / arm
            receipt = load_json(arm_directory / "receipt.json")
            frame_rows = load_rows(arm_directory / "per-message.jsonl")
            assert sha256((arm_directory / "per-message.jsonl").read_bytes()) == receipt["per_message_sha256"]
            assert sha256((arm_directory / "receiver.tar.xz").read_bytes()) == receipt["receiver_sha256"]
            assert (arm_directory / "receiver.tar.xz").stat().st_size == receipt["receiver_bytes"]
            wire_bytes = (arm_directory / "updates.bin").read_bytes()
            assert sha256(wire_bytes) == receipt["wire_sha256"]
            stream = io.BytesIO(wire_bytes)
            previous_by_office = {}
            for frame, source in zip(frame_rows, manifest, strict=True):
                data = stream.read(frame["frame_bytes"])
                assert (
                    frame["frame_sha256"] == sha256(data)
                    and frame["target_sha256"] == source["sha256"] == frame["restored_sha256"]
                )
                assert (
                    frame["prior_sha256"] == previous_by_office.get(frame["office"])
                    and frame["office"] == source["group"]
                )
                previous_by_office[frame["office"]] = source["sha256"]
                assert frame["frame_bytes"] >= 20 and frame["charged_header_bytes"] == 20
                writer.writerow(
                    [
                        arm,
                        frame["office"],
                        frame["forecast_id"],
                        frame["kind"],
                        frame["prior_sha256"],
                        frame["target_sha256"],
                        frame["frame_bytes"],
                        frame["frame_sha256"],
                        frame["restored_sha256"],
                        frame["mode"],
                    ]
                )
            assert stream.read() == b"" and len(frame_rows) == receipt["exact_decodes"] == len(manifest)
            assert (
                receipt["total_frames_bytes"]
                == len(wire_bytes)
                == receipt["initial_seed_frame_bytes"] + receipt["revision_frame_bytes"]
            )
            assert receipt["one_install_total_bytes"] == receipt["receiver_bytes"] + len(wire_bytes)
            receipts[arm] = receipt
            cases[arm] = frame_rows
    for pair in (("pooled-trained-stack", "pooled-pretrained-stack"), ("pooled-trained-q8", "pooled-pretrained-q8")):
        left, right = [receipts[name]["receiver_members_sha256"] for name in pair]
        assert left.keys() == right.keys() and [k for k in left if left[k] != right[k]] == ["model.q8"]
    comparisons = [comparison(cases, protocol["primary"], control) for control in protocol["attribution_baselines"]]
    comparisons += [
        comparison(cases, "pooled-trained-q8", base) for base in ("pooled-pretrained-q8", "pooled-no-model")
    ]
    ranked = sorted(protocol["classical_comparators"], key=lambda k: receipts[k]["one_install_total_bytes"])
    result = {
        "protocol_sha256": sha256((HERE / "protocol.json").read_bytes()),
        "manifest_sha256": sha256(args.manifest.read_bytes()),
        "cases": len(manifest),
        "source_bytes": sum(x["bytes"] for x in manifest),
        "offices": len({x["group"] for x in manifest}),
        "round_trips": sum(x["exact_decodes"] for x in receipts.values()),
        "frames_csv_sha256": sha256((args.output / "frames.csv").read_bytes()),
        "arms": receipts,
        "registered_comparisons": comparisons,
        "lowest_conventional_cold": ranked[0],
        "lowest_conventional_updates": min(
            protocol["classical_comparators"], key=lambda k: receipts[k]["revision_frame_bytes"]
        ),
        "trained_stack_minus_lowest_conventional_cold_bytes": receipts[protocol["primary"]]["one_install_total_bytes"]
        - receipts[ranked[0]]["one_install_total_bytes"],
    }
    (args.output / "results.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    sys.stdout.write(json.dumps({k: v for k, v in result.items() if k != "arms"}) + "\n")
