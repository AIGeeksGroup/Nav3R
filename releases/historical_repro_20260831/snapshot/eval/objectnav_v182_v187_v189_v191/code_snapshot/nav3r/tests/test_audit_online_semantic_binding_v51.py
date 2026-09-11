from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_online_semantic_binding_v51 import (
    agent_points_to_world,
    audit,
    read_labels,
)


def save_cache(path: Path, points: torch.Tensor, features: torch.Tensor) -> None:
    mask = torch.ones(1, 1, len(points), dtype=torch.bool)
    torch.save(
        {
            "schema": "nav3r-online-candidate-local-decision-cache/v26",
            "goal_coordinates_in_artifact": False,
            "point_reference_pose_c2w_opengl": np.eye(4, dtype=np.float32),
            "local_memory": {
                "local_point_mask": mask,
                "local_semantic_mask": mask.clone(),
                "local_point_locs": points.reshape(1, 1, -1, 3),
                "local_semantic_features": features.reshape(
                    1, 1, len(points), -1
                ),
            },
        },
        path,
    )


def labels(tmp_path: Path) -> tuple[Path, list[dict[str, object]]]:
    rows = []
    for decision in range(2):
        rows.append(
            {
                "schema": "nav3r-objectnav-training-teacher/v26",
                "split": "train",
                "scene_id": "scene-a",
                "episode_identity_sha256": "episode-a",
                "decision_index": decision,
                "training_cache_path": str(tmp_path / f"cache-{decision}.pt"),
            }
        )
    path = tmp_path / "labels.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return path, rows


def test_agent_to_world_inverts_reference_axes() -> None:
    points = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [10.0, 20.0, 30.0]
    world = agent_points_to_world(points, pose)
    assert np.allclose(world, [[11.0, 23.0, 28.0]])


def test_semantic_binding_passes_same_and_rejects_wrong_voxels(
    tmp_path: Path,
) -> None:
    label_path, rows = labels(tmp_path)
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    for decision in range(2):
        save_cache(tmp_path / f"cache-{decision}.pt", points, features)
    assert read_labels(label_path) == rows
    result = audit(
        rows,
        voxel_size_m=0.05,
        minimum_wrong_distance_m=0.5,
        maximum_pairs_per_transition=16,
        maximum_voxels_per_cache=16,
        minimum_pair_count=2,
        minimum_scene_count=1,
        minimum_same_median=0.9,
        minimum_median_gain=0.9,
    )
    assert result["status"] == "pass"
    assert result["paired_voxel_count"] == 2
    assert result["same_voxel_cosine"]["median"] == 1.0
    assert result["wrong_voxel_cosine"]["median"] == 0.0


def test_label_reader_rejects_validation_split(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema": "nav3r-objectnav-training-teacher/v26",
                "split": "val",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        read_labels(path)
    except RuntimeError as error:
        assert "official train only" in str(error)
    else:
        raise AssertionError("validation labels must fail closed")


def test_insufficient_binding_data_is_serializable_failure(tmp_path: Path) -> None:
    _, rows = labels(tmp_path)
    points = torch.tensor([[0.0, 0.0, 0.0]])
    features = torch.tensor([[1.0, 0.0]])
    save_cache(tmp_path / "cache-0.pt", points, features)
    save_cache(tmp_path / "cache-1.pt", points, features)
    result = audit(
        rows[:1],
        voxel_size_m=0.05,
        minimum_wrong_distance_m=0.5,
        maximum_pairs_per_transition=16,
        maximum_voxels_per_cache=16,
        minimum_pair_count=2,
        minimum_scene_count=1,
        minimum_same_median=0.5,
        minimum_median_gain=0.1,
    )
    assert result["status"] == "fail"
    json.dumps(result, allow_nan=False)
    assert result["same_voxel_cosine"]["median"] is None
