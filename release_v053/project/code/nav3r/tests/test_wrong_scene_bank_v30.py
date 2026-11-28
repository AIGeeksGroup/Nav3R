from __future__ import annotations

import json
import sys

import pytest

from scripts import prepare_wrong_scene_bank_v30 as module


def _row(tmp_path, index: int) -> dict:
    cache = tmp_path / f"cache-{index}.pt"
    cache.write_bytes(b"cache")
    return {
        "episode_identity_sha256": f"{index:064x}",
        "scene_id": f"scene-{index}",
        "split": "train",
        "object_category": "chair",
        "decision_index": 0,
        "candidate_count": 10,
        "candidate_with_point_evidence_count": 8,
        "local_token_count": 256,
        "training_cache_path": str(cache),
        "goal_coordinates_in_training_cache": False,
        "decision_label": 1,
        "target_candidate_index": 7,
        "success": 1.0,
    }


def test_safe_wrong_scene_bank_strips_labels_outcomes_and_goal_fields(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "labels.jsonl"
    source_rows = [_row(tmp_path, index) for index in range(3)]
    source_rows[0].pop("local_token_count")
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in source_rows),
        encoding="utf-8",
    )
    output = tmp_path / "bank.jsonl"
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--input",
            str(source),
            "--task",
            "objectnav",
            "--output",
            str(output),
            "--report",
            str(report),
        ],
    )
    module.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 3
    assert all(row["contains_teacher_decision"] is False for row in rows)
    assert all(row["contains_navigation_outcome"] is False for row in rows)
    assert all(row["contains_goal_coordinates"] is False for row in rows)
    assert all("decision_label" not in row for row in rows)
    assert all("target_candidate_index" not in row for row in rows)
    assert all("success" not in row for row in rows)
    assert rows[0]["local_token_count"] >= 0
    summary = json.loads(report.read_text())
    assert summary["status"] == "pass"
    assert summary["scene_count"] == 3


def test_safe_wrong_scene_bank_requires_no_goal_cache_proof(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _row(tmp_path, 0)
    row["goal_coordinates_in_training_cache"] = None
    source = tmp_path / "labels.jsonl"
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--input",
            str(source),
            "--task",
            "objectnav",
            "--output",
            str(tmp_path / "bank.jsonl"),
            "--report",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(ValueError, match="no-goal cache proof"):
        module.main()
