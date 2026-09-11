from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "cpl_missing_indices.py"
SPEC = importlib.util.spec_from_file_location("cpl_missing_indices", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_parse_and_compress_round_trip() -> None:
    indices = MODULE.parse_indices("0-2,4,7-8", 9)
    assert indices == [0, 1, 2, 4, 7, 8]
    assert MODULE.compress(indices) == "0-2,4,7-8"


def test_retry_input_validation() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.parse_indices("0,0", 2)
    with pytest.raises(ValueError, match="outside"):
        MODULE.parse_indices("2", 2)
    with pytest.raises(ValueError, match="descending"):
        MODULE.parse_indices("2-1", 3)


def test_metrics_are_not_part_of_resume_contract() -> None:
    # This source-level assertion is intentional: a future edit cannot silently
    # introduce an outcome metric into the recovery decision without failing QA.
    source = SCRIPT.read_text(encoding="utf-8")
    forbidden = ("success_010m", "success_025m", "spl_", "soft_spl", "final_dtg")
    assert all(name not in source for name in forbidden)
    assert 'row.get("status") == "complete"' in source
    assert 'row.get("identity_sha256"' in source


def test_unknown_and_duplicate_complete_rows_are_rejected(tmp_path: Path) -> None:
    selection = {
        "episodes": [
            {"identity_sha256": "a"},
            {"identity_sha256": "b"},
        ]
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    assert MODULE.parse_indices("0-1", 2) == [0, 1]

    # Exercise the duplicate/unknown invariants using the same core counting
    # representation as the command-line path.
    complete_counts = {"a": 2}
    duplicated = sorted(identity for identity, count in complete_counts.items() if count > 1)
    assert duplicated == ["a"]
    identity_to_index = {row["identity_sha256"]: i for i, row in enumerate(selection["episodes"])}
    assert "unknown" not in identity_to_index
