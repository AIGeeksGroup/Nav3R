from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from scripts.audit_online_candidate_cache_v26 import audit_row, sha256_file


def artifact(tmp_path: Path) -> tuple[dict, dict]:
    path = tmp_path / "decision.pt"
    query_valid = torch.tensor([[True, True]])
    goal_valid = torch.tensor([[True, True, False]])
    payload = {
        "schema": "nav3r-online-candidate-local-decision-cache/v26",
        "episode_identity_sha256": "episode",
        "decision_index": 0,
        "captured_before_policy_decision": True,
        "goal_coordinates_in_artifact": False,
        "rollout_policy": "frozen_mtu3d_baseline",
        "frozen_mtu3d_prompt_activation_in_artifact": True,
        "frozen_mtu3d_prompt_activation_source": (
            "same_stage2_forward_used_for_frozen_baseline"
        ),
        "second_language_model_used_for_point_goal": False,
        "batch": {
            "query_pad_masks": query_valid,
            "query_locs": torch.zeros(1, 2, 6),
            "real_obj_pad_masks": torch.tensor([[True, False]]),
            "mtu3d_goal_tokens": torch.randn(1, 3, 10),
            "mtu3d_goal_valid": goal_valid,
        },
        "local_memory": {
            "local_backbone_features": torch.randn(1, 2, 64, 12),
            "local_point_mask": torch.ones(1, 2, 64, dtype=torch.bool),
            "local_has_evidence": query_valid.clone(),
        },
    }
    torch.save(payload, path)
    row = {
        "schema": "nav3r-vlnce-training-teacher/v30",
        "split": "train",
        "training_collection_role": "official_train",
        "computed_after_policy_decision": True,
        "used_to_control_rollout": False,
        "teacher_coordinates_used_for_control": False,
        "teacher_coordinates_in_label_artifact": False,
        "goal_coordinates_in_training_cache": False,
        "rollout_policy": "frozen_mtu3d_baseline",
        "training_cache_path": str(path),
        "training_cache_sha256": sha256_file(path),
        "episode_identity_sha256": "episode",
        "decision_index": 0,
        "scene_id": "scene",
        "target_candidate_index": 0,
        "decision_label": 1,
    }
    return row, payload


def save_changed(row: dict, payload: dict) -> None:
    path = Path(row["training_cache_path"])
    torch.save(payload, path)
    row["training_cache_sha256"] = sha256_file(path)


def test_v59_cache_audit_accepts_same_forward_frozen_prompt(tmp_path: Path) -> None:
    row, _ = artifact(tmp_path)
    result = audit_row(row, require_frozen_mtu3d_goal_dim=10)
    assert result["frozen_mtu3d_prompt_token_count"] == 2


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        (
            "frozen_mtu3d_prompt_activation_in_artifact",
            False,
            "prompt provenance",
        ),
        (
            "second_language_model_used_for_point_goal",
            True,
            "second language model",
        ),
        (
            "frozen_mtu3d_prompt_activation_source",
            "different_forward",
            "source drift",
        ),
    ],
)
def test_v59_cache_audit_rejects_prompt_provenance_drift(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    row, payload = artifact(tmp_path)
    changed = copy.deepcopy(payload)
    changed[key] = value
    save_changed(row, changed)
    with pytest.raises(ValueError, match=message):
        audit_row(row, require_frozen_mtu3d_goal_dim=10)


def test_v59_cache_audit_rejects_prompt_dimension_drift(tmp_path: Path) -> None:
    row, _ = artifact(tmp_path)
    with pytest.raises(ValueError, match="dimension drift"):
        audit_row(row, require_frozen_mtu3d_goal_dim=768)


def test_v172_cache_audit_accepts_explicit_v171_on_policy_capture(
    tmp_path: Path,
) -> None:
    row, payload = artifact(tmp_path)
    row["schema"] = "nav3r-objectnav-training-teacher/v86"
    row["rollout_policy"] = "frozen_v171_point_policy"
    changed = copy.deepcopy(payload)
    changed["rollout_policy"] = "frozen_v171_point_policy"
    save_changed(row, changed)
    result = audit_row(
        row,
        require_frozen_mtu3d_goal_dim=10,
        expected_rollout_policy="frozen_v171_point_policy",
    )
    assert result["identity"] == ["episode", 0]


def test_v177_cache_audit_requires_bounded_policy_reconstruction_quality(
    tmp_path: Path,
) -> None:
    row, payload = artifact(tmp_path)
    row["schema"] = "nav3r-objectnav-training-teacher/v86"
    row["rollout_policy"] = "frozen_v175_bounded_source_policy"
    changed = copy.deepcopy(payload)
    changed["rollout_policy"] = "frozen_v175_bounded_source_policy"
    changed["reconstruction_quality"] = {
        "schema": "nav3r-zplusm-reconstruction-quality-snapshot/v1",
        "attempted_updates": 10,
        "accepted_updates": 8,
        "rejected_updates": 2,
        "acceptance_rate": 0.8,
        "last_attempt": {"zplusm_update_accepted": False},
        "last_accepted": {"zplusm_update_accepted": True},
        "goal_coordinates_used": False,
    }
    save_changed(row, changed)
    result = audit_row(
        row,
        require_frozen_mtu3d_goal_dim=10,
        expected_rollout_policy="frozen_v175_bounded_source_policy",
    )
    assert result["reconstruction_quality"]["acceptance_rate"] == 0.8
    missing = copy.deepcopy(changed)
    del missing["reconstruction_quality"]
    save_changed(row, missing)
    with pytest.raises(ValueError, match="reconstruction quality provenance"):
        audit_row(
            row,
            require_frozen_mtu3d_goal_dim=10,
            expected_rollout_policy="frozen_v175_bounded_source_policy",
        )


def test_v172_cache_audit_rejects_unregistered_policy_mismatch(
    tmp_path: Path,
) -> None:
    row, _ = artifact(tmp_path)
    with pytest.raises(ValueError, match="rollout policy drift"):
        audit_row(row, expected_rollout_policy="frozen_v171_point_policy")


def test_vlnce_geometry_only_decision_requires_explicit_dataset_level_mode(
    tmp_path: Path,
) -> None:
    row, payload = artifact(tmp_path)
    changed = copy.deepcopy(payload)
    point_mask = changed["local_memory"]["local_point_mask"]
    changed["local_memory"].update(
        {
            "local_semantic_features": torch.zeros(*point_mask.shape, 10),
            "local_semantic_mask": torch.zeros_like(point_mask),
            "local_semantic_coverage": torch.zeros(1, 2),
            "same_source_semantic_lifting": (
                "nearest_frozen_mtu3d_rgb_segment_in_candidate_local_metric_frame"
            ),
        }
    )
    changed["batch"].update(
        {
            "ptv3_segment_locs": torch.zeros(1, 1, 3),
            "ptv3_segment_semantic_features": torch.zeros(1, 1, 10),
            "ptv3_segment_valid": torch.zeros(1, 1, dtype=torch.bool),
        }
    )
    save_changed(row, changed)
    with pytest.raises(ValueError, match="no lifted semantic point"):
        audit_row(row, require_semantic_dim=10)
    result = audit_row(
        row,
        require_semantic_dim=10,
        allow_empty_semantic_decisions=True,
    )
    assert result["has_lifted_semantic_point"] is False
    assert result["local_point_count"] > 0
