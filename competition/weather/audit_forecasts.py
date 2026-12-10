"""Check the tested forecasts against every full original forecast from which training rows were selected."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORDS = re.compile(rb"[a-z0-9]+")
BOUNDARY = re.compile(rb"(?m)^(?=FXUS\d\d [A-Z]{4}(?:\s+\d{6})?\r?\nAFD[A-Z]{3})")


def signature(raw):
    words = WORDS.findall(raw.lower())
    shingles = {b" ".join(words[i : i + 5]) for i in range(len(words) - 4)}
    return hashlib.sha256(b" ".join(words)).hexdigest(), shingles


def matches(shingles, sets, posting):
    candidates = set()
    for shingle in shingles:
        candidates.update(posting.get(shingle, ()))
    for idx in candidates:
        other = sets[idx]
        if 5 * min(len(shingles), len(other)) < 4 * max(len(shingles), len(other)):
            continue
        intersection = len(other & shingles)
        union = len(other) + len(shingles) - intersection
        if 5 * intersection >= 4 * union:
            yield idx, intersection, union


def audit(manifest, metadata, cache):
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    month_rows = [json.loads(line) for line in metadata.read_bytes().splitlines()]
    shared = {r["group"] for r in rows} & {r["office"] for r in month_rows}
    if shared:
        raise ValueError(f"Training and evaluation offices overlap: {sorted(shared)}")
    raw_hashes = {r["sha256"] for r in rows}
    normalized, sets, frequencies = set(), [], Counter()
    for row in rows:
        raw = (manifest.parent / row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("An evaluation bulletin differs from its manifest")
        norm, shingles = signature(raw)
        if not shingles:
            raise ValueError("Expected at least five words per bulletin")
        normalized.add(norm)
        sets.append(shingles)
        frequencies.update(shingles)
    posting = defaultdict(list)
    for idx, shingles in enumerate(sets):
        # An overlap of >=80% must hit this prefix, regardless of its order.
        width = len(shingles) - (4 * len(shingles) + 4) // 5 + 1
        for item in sorted(shingles, key=lambda s: (frequencies[s], s))[:width]:
            posting[item].append(idx)
    training = exact = normalized_exact = 0
    cross, within = [], []
    for row in month_rows:
        raw = (cache / row["file"]).read_bytes()
        if len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed source file {row['file']}")
        parts = [body for body in BOUNDARY.split(raw) if body.startswith(b"FXUS")]
        if len(parts) != row["products"]:
            raise ValueError(f"Forecast count changed in {row['file']}")
        for index, document in enumerate(parts):
            training += 1
            norm, shingles = signature(document)
            exact += hashlib.sha256(document).hexdigest() in raw_hashes
            normalized_exact += norm in normalized
            for idx, numerator, denominator in matches(shingles, sets, posting):
                cross.append([row["file"], index + 1, rows[idx]["id"], numerator, denominator])
    for idx, shingles in enumerate(sets):
        for other, numerator, denominator in matches(shingles, sets, posting):
            if other < idx:
                within.append([rows[other]["id"], rows[idx]["id"], numerator, denominator])
    return {
        "threshold": "Jaccard >= 0.8 on sets of lowercase ASCII five-word shingles",
        "full_training_source_documents": training,
        "test_documents": len(rows),
        "cross_pairs": training * len(rows),
        "training_offices": len({r["office"] for r in month_rows}),
        "test_offices": len({r["group"] for r in rows}),
        "shared_offices": sorted(shared),
        "cross_raw_exact": exact,
        "cross_normalized_exact": normalized_exact,
        "cross_near": cross,
        "within_test_near": within,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test_manifest", type=Path)
    p.add_argument("nws_office_months", type=Path)
    p.add_argument("month_cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(audit(a.test_manifest, a.nws_office_months, a.month_cache), separators=(",", ":")) + "\n"
    )
