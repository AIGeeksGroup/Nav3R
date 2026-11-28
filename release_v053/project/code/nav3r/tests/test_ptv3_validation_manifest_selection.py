from __future__ import annotations

import pytest

from scripts.finalize_ptv3_validation_manifest import select_validation_panel


def test_selection_keeps_anchor_and_ranks_only_passed_candidates() -> None:
    candidates = [
        {"scene_id": "anchor", "status": "passed", "valid_ovon_decisions": 10},
        {"scene_id": "large", "status": "passed", "valid_ovon_decisions": 100},
        {"scene_id": "medium", "status": "passed", "valid_ovon_decisions": 50},
        {"scene_id": "bad", "status": "alignment_rejected", "valid_ovon_decisions": 1000},
    ]
    selected = select_validation_panel(
        candidates, panel_size=3, required_scene_ids=["anchor"]
    )
    assert [row["scene_id"] for row in selected] == ["anchor", "large", "medium"]


def test_selection_rejects_missing_required_anchor() -> None:
    with pytest.raises(RuntimeError, match="Required validation scenes"):
        select_validation_panel(
            [{"scene_id": "other", "status": "passed", "valid_ovon_decisions": 1}],
            panel_size=1,
            required_scene_ids=["anchor"],
        )
