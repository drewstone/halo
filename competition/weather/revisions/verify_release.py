"""Verify that the readable release emits the registered wire and charge both installations."""

import argparse
import io
import json
import tempfile
from pathlib import Path

import evaluate
from receiver import U32


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def read_frames(wire):
    stream = io.BytesIO(wire)
    frames = []
    while header := stream.read(U32.size):
        if len(header) != U32.size:
            raise ValueError("Truncated frame length")
        length = U32.unpack(header)[0]
        data = stream.read(length)
        if len(data) != length:
            raise ValueError("Truncated frame")
        frames.append((len(frames), header + data))
    return frames


def verify_arm(arm, original, release, manifest, jobs):
    original_receipt = json.loads((original / "receipt.json").read_bytes())
    reproduced_receipt = json.loads((release / "receipt.json").read_bytes())
    wire = (original / "updates.bin").read_bytes()
    if wire != (release / "updates.bin").read_bytes():
        raise ValueError(f"Different reproduced frames for {arm}")
    capsule = (original / "receiver.tar.xz").read_bytes()
    if capsule != (release / "receiver.tar.xz").read_bytes():
        raise ValueError(f"Different registered receiver for {arm}")
    for key in (
        "receiver_members_sha256",
        "receiver_bytes",
        "wire_sha256",
        "revision_modes",
        "initial_seed_frame_bytes",
        "revision_frame_bytes",
        "one_install_total_bytes",
        "exact_decodes",
    ):
        if original_receipt[key] != reproduced_receipt[key]:
            raise ValueError(f"Different {key} for {arm}")
    original_cases = read_rows(original / "per-message.jsonl")
    release_cases = read_rows(release / "per-message.jsonl")
    for initial, repeated in zip(original_cases, release_cases, strict=True):
        initial.pop("encoder_worker_seconds")
        repeated.pop("encoder_worker_seconds")
        if initial != repeated:
            raise ValueError(f"Different decision or decoded bytes for {initial['forecast_id']}")

    frames = read_frames(wire)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "readable.tar.xz"
        readable_members = evaluate.package(archive, arm, "readable")
        registered_members = original_receipt["receiver_members_sha256"]
        if readable_members.keys() != registered_members.keys():
            raise ValueError(f"Registered and readable receivers have different components for {arm}")
        changed_files = sorted(key for key in readable_members if readable_members[key] != registered_members[key])
        permitted_changes = sorted({"context_model.py", "receiver.py"} & registered_members.keys())
        if changed_files != permitted_changes:
            raise ValueError(f"Unexpected receiver changes in {arm}: {changed_files}")
        restored = evaluate.restore_all(archive, frames, manifest, jobs)
        readable_capsule = archive.read_bytes()
    if len(restored) != len(original_cases) or len(original_cases) != len(manifest):
        raise ValueError(f"Reconstruction coverage differs for {arm}")
    for index, record in enumerate(manifest):
        restored_hash = evaluate.digest(restored[index])
        if restored_hash != record["sha256"] or restored_hash != original_cases[index]["restored_sha256"]:
            raise ValueError(f"Readable receiver failed on {record['path']}")

    return {
        "bulletins": len(manifest),
        "exact_receipts_excluding_timing": len(release_cases),
        "readable_receiver_exact_reconstructions": len(restored),
        "wire_sha256": evaluate.digest(wire),
        "wire_bytes_including_seeds": len(wire),
        "unchanged_seed_frame_bytes": original_receipt["initial_seed_frame_bytes"],
        "unchanged_revision_frame_bytes": original_receipt["revision_frame_bytes"],
        "registered_receiver_bytes": len(capsule),
        "registered_receiver_sha256": evaluate.digest(capsule),
        "registered_one_install_total_bytes": len(capsule) + len(wire),
        "readable_receiver_bytes": len(readable_capsule),
        "readable_receiver_sha256": evaluate.digest(readable_capsule),
        "readable_one_install_total_bytes": len(readable_capsule) + len(wire),
        "supplemental_readable_install_difference_bytes": len(readable_capsule) - len(capsule),
        "changed_receiver_members": changed_files,
        "changed_member_hashes": {
            name: {"registered_sha256": registered_members[name], "readable_sha256": readable_members[name]}
            for name in changed_files
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--arms", choices=evaluate.ARMS, nargs="+", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    evaluate.ASSETS = args.assets.resolve()
    manifest = read_rows(args.manifest)
    results = {arm: verify_arm(arm, args.original / arm, args.release / arm, manifest, args.jobs) for arm in args.arms}
    report = {
        "manifest_sha256": evaluate.digest(args.manifest.read_bytes()),
        "scope": "Separate release equivalence check. Original registered receiver remains the primary cold measurement.",
        "arms": results,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
