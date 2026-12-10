"""Lossless selection and daily reset boundaries in the competition's NWS evaluator."""

import gzip
import hashlib
import json
import zipfile

import pytest

from competition.weather import holdout


def test_same_minute_correction_and_repeat_use_registered_tie_break_and_exact_bytes(tmp_path):
    cache = tmp_path / "archives"
    cache.mkdir()
    offices = (holdout.HERE / "offices.txt").read_text().splitlines()
    for office in offices:
        (cache / f"{office}.zip").write_bytes(b"No results")
    first = b"\x01Forecast at noon.\r\n  Wind 20 kt.\r\n"
    correction = b"\x01Forecast at noon.\r\n  Wind 25 kt.\r\n"
    tomorrow = b"Next evening. \r\n"
    office = offices[0]
    product = f"AFD{office}"
    with zipfile.ZipFile(cache / f"{office}.zip", "w") as archive:
        archive.writestr(f"{product}_202612031200_correction.txt", correction)
        archive.writestr(f"{product}_202612031200_original.txt", first)
        archive.writestr(f"{product}_202612031210_repeat.txt", first)
        archive.writestr(f"{product}_202612042110.txt", tomorrow)
        archive.writestr(f"{product}_202612060000.txt", b"After the window")

    holdout.build(tmp_path)

    expected = sorted([first, correction], key=lambda raw: hashlib.sha256(raw).digest()) + [tomorrow]
    records = [json.loads(line) for line in (tmp_path / "manifest.jsonl").read_bytes().splitlines()]
    assert [(tmp_path / row["path"]).read_bytes() for row in records] == expected
    with gzip.open(tmp_path / "direct.jsonl.gz", "rt", encoding="utf-8") as src:
        assert [json.loads(line)["text"].encode("utf-8") for line in src] == [expected[0], tomorrow]
    receipt = json.loads((tmp_path / "sources.json").read_bytes())
    assert receipt["exact_duplicate_issuances_skipped"] == 1
    assert len(receipt["missing_office_days"]) == 178


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
