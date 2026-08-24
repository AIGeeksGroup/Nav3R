from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.mtu3d_objectnav_worker import (
    CumulativeRawRGBD,
    CumulativeZPlusM,
    apply_candidate_local_control,
    geometry_pose_key,
    select_wrong_scene_source,
    transplant_wrong_scene_memory_matched,
)


class _Provider:
    def __init__(self) -> None:
        self.calls = []
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def reconstruct(self, images, **kwargs):
        self.calls.append((np.asarray(images).copy(), kwargs))
        points = np.zeros((2, 2, 3), dtype=np.float32)
        points[..., 2] = 1.0
        return {
            "current_points_camera": points,
            "current_confidence": np.ones((2, 2), dtype=np.float32),
            "runtime": {"source": "fake"},
        }


def _local_memory() -> dict:
    query = torch.tensor([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    locations = query[:, :, None, :].expand(-1, -1, 3, -1).clone()
    locations[..., 0] += torch.tensor([0.1, 0.2, 0.3])
    locations[:, 1, :, 1] += 0.4
    mask = torch.ones(1, 2, 3, dtype=torch.bool)
    return {
        "local_backbone_features": torch.arange(12, dtype=torch.float32).reshape(1, 2, 3, 2),
        "local_point_locs": locations,
        "local_point_distance": torch.ones(1, 2, 3),
        "local_point_mask": mask,
        "local_shell_index": torch.zeros(1, 2, 3, dtype=torch.int8),
        "local_shell_counts": torch.tensor([[[3, 0, 0], [3, 0, 0]]]),
        "local_has_evidence": torch.ones(1, 2, dtype=torch.bool),
        "local_confidence": torch.ones(1, 2, 3),
        "local_semantic_features": torch.ones(1, 2, 3, 4),
        "local_semantic_mask": mask.clone(),
        "local_semantic_coverage": torch.ones(1, 2),
        "query_locs": query,
        "query_valid": torch.ones(1, 2, dtype=torch.bool),
    }


def test_online_candidate_controls_isolate_factors_and_shuffle_binding() -> None:
    source = _local_memory()
    no_ptv3 = apply_candidate_local_control(source, "ptv3_backbone_zero")
    assert torch.count_nonzero(no_ptv3["local_backbone_features"]) == 0
    assert torch.equal(no_ptv3["local_semantic_features"], source["local_semantic_features"])

    no_semantics = apply_candidate_local_control(source, "semantic_zero")
    assert torch.count_nonzero(no_semantics["local_semantic_features"]) == 0
    assert torch.equal(no_semantics["local_semantic_mask"], source["local_semantic_mask"])
    assert bool(no_semantics["local_has_evidence"].all())

    shuffled = apply_candidate_local_control(source, "candidate_binding_shuffle")
    assert torch.equal(shuffled["query_locs"], source["query_locs"])
    assert torch.equal(
        shuffled["local_backbone_features"][0, 0],
        source["local_backbone_features"][0, 1],
    )
    relative = shuffled["local_point_locs"][0, 0] - shuffled["query_locs"][0, 0, :3]
    expected = source["local_point_locs"][0, 1] - source["query_locs"][0, 1, :3]
    assert torch.allclose(relative, expected)

    coordinate_shuffle = apply_candidate_local_control(
        source, "coordinate_shuffle"
    )
    assert torch.equal(
        coordinate_shuffle["local_backbone_features"],
        source["local_backbone_features"],
    )
    assert torch.equal(
        coordinate_shuffle["local_semantic_features"],
        source["local_semantic_features"],
    )
    assert not torch.equal(
        coordinate_shuffle["local_point_locs"], source["local_point_locs"]
    )
    assert torch.allclose(
        coordinate_shuffle["local_point_locs"][0, 0]
        - coordinate_shuffle["query_locs"][0, 0, :3],
        torch.flip(
            source["local_point_locs"][0, 1]
            - source["query_locs"][0, 1, :3],
            dims=(0,),
        ),
    )

    semantic_source = _local_memory()
    semantic_source["local_semantic_features"] = torch.arange(
        24, dtype=torch.float32
    ).reshape(1, 2, 3, 4)
    semantic_shuffle = apply_candidate_local_control(
        semantic_source, "semantic_shuffle"
    )
    assert torch.equal(
        semantic_shuffle["local_point_locs"], semantic_source["local_point_locs"]
    )
    assert torch.equal(
        semantic_shuffle["local_backbone_features"],
        semantic_source["local_backbone_features"],
    )
    assert not torch.equal(
        semantic_shuffle["local_semantic_features"],
        semantic_source["local_semantic_features"],
    )
    assert torch.equal(
        semantic_shuffle["local_semantic_features"][0, 0],
        semantic_source["local_semantic_features"][0, 1],
    )
    assert torch.equal(
        semantic_shuffle["local_semantic_features"][0, 1],
        semantic_source["local_semantic_features"][0, 0],
    )


def test_wrong_scene_transplant_matches_target_mass_and_uses_source_content() -> None:
    target = _local_memory()
    target["local_point_mask"][0, 0, 2] = False
    target["local_semantic_mask"][0, 0, 1:] = False
    target["local_semantic_mask"][0, 1, 2] = False
    source = _local_memory()
    source["local_backbone_features"] += 1000.0
    source["local_semantic_features"] *= 17.0
    source["local_point_mask"][0, 1, 1:] = False
    source["local_semantic_mask"][0, 1, 1:] = False

    transplanted = transplant_wrong_scene_memory_matched(
        target, source, seed=20260816
    )
    assert torch.equal(
        transplanted["local_point_mask"].sum(dim=-1),
        target["local_point_mask"].sum(dim=-1),
    )
    assert torch.equal(
        (
            transplanted["local_point_mask"]
            & transplanted["local_semantic_mask"]
        ).sum(dim=-1),
        (target["local_point_mask"] & target["local_semantic_mask"]).sum(dim=-1),
    )
    assert float(transplanted["local_backbone_features"].max()) >= 1000.0
    assert torch.equal(transplanted["query_locs"], target["query_locs"])


def test_wrong_scene_selector_is_fixed_and_uses_three_distinct_scenes() -> None:
    rows = [
        {
            "scene_id": f"scene-{index}",
            "episode_identity_sha256": str(index) * 64,
            "decision_index": index,
            "candidate_count": 10 + index,
            "candidate_with_point_evidence_count": 5,
            "local_token_count": 20,
            "object_category": "chair",
        }
        for index in range(5)
    ]
    selected = [
        select_wrong_scene_source(
            rows,
            target_scene_id="scene-0",
            target_category="chair",
            target_decision_index=0,
            target_candidate_count=10,
            target_covered_candidate_count=5,
            target_local_token_count=20,
            replica=replica,
        )
        for replica in (1, 2, 3)
    ]
    assert len({row["scene_id"] for row in selected}) == 3
    assert all(row["scene_id"] != "scene-0" for row in selected)
    assert all(row["object_category"] == "chair" for row in selected)


def test_objectnav_wrong_scene_selector_never_falls_back_to_another_category() -> None:
    rows = [
        {
            "scene_id": f"chair-{index}",
            "episode_identity_sha256": str(index) * 64,
            "decision_index": 0,
            "candidate_count": 10,
            "candidate_with_point_evidence_count": 8,
            "local_token_count": 64,
            "object_category": "chair",
        }
        for index in range(2)
    ]
    rows.append(
        {
            "scene_id": "bed-perfect-match",
            "episode_identity_sha256": "9" * 64,
            "decision_index": 0,
            "candidate_count": 10,
            "candidate_with_point_evidence_count": 8,
            "local_token_count": 64,
            "object_category": "bed",
        }
    )
    with pytest.raises(RuntimeError, match="three different train source scenes"):
        select_wrong_scene_source(
            rows,
            target_scene_id="target",
            target_category="chair",
            target_decision_index=0,
            target_candidate_count=10,
            target_covered_candidate_count=8,
            target_local_token_count=64,
            replica=1,
        )


def test_geometry_pose_key_deduplicates_round_trip_noise_but_not_heading() -> None:
    pose = np.eye(4, dtype=np.float32)
    noisy = pose.copy()
    noisy[0, 3] += 1.0e-7
    turned = pose.copy()
    turned[:3, :3] = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    assert geometry_pose_key(pose) == geometry_pose_key(noisy)
    assert geometry_pose_key(pose) != geometry_pose_key(turned)


def test_raw_rgbd_control_unprojects_and_accumulates_without_zplusm() -> None:
    cumulative = CumulativeRawRGBD(
        maximum_points=100,
        voxel_m=0.01,
        sensor_hfov_degrees=90.0,
        pixel_stride=2,
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[..., 0] = np.arange(4, dtype=np.uint8)[None, :]
    depth = np.ones((4, 4), dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    runtime = cumulative.update(
        image[None], depth, pose, pose[None], depth[None]
    )
    assert runtime["point_source_mode"] == "raw_habitat_rgbd_accumulation"
    assert runtime["raw_rgbd_valid_sampled_pixels"] == 4
    assert len(cumulative.points) == 4
    np.testing.assert_allclose(cumulative.points[:, 2], -1.0)
    assert np.all(cumulative.confidence == 1.0)
    assert np.all(cumulative.observation_count == 1.0)
    assert np.all(cumulative.age == 0.0)

    translated = pose.copy()
    translated[0, 3] = 1.0
    cumulative.update(
        image[None], depth, translated, translated[None], depth[None]
    )
    assert len(cumulative.points) > 4
    assert float(cumulative.observation_count.max()) >= 1.0
    assert set(cumulative.age.tolist()) == {0.0, 1.0}
    cumulative.reset_stream_session()
    assert len(cumulative.points) > 0
    cumulative.reset()
    assert len(cumulative.points) == 0
    assert len(cumulative.observation_count) == 0


def test_cumulative_zplusm_passes_poses_and_map_hints_and_resets_provider():
    provider = _Provider()
    cumulative = CumulativeZPlusM(
        provider=provider,
        maximum_points=100,
        voxel_m=0.01,
        minimum_scale_matches=1,
        maximum_median_depth_error_m=0.01,
        maximum_p90_depth_error_m=0.01,
    )
    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    poses = np.stack([np.eye(4, dtype=np.float32)] * 2)

    depths = np.stack([depth, depth])
    cumulative.update(images, depth, poses[-1], poses, depths)
    first_kwargs = provider.calls[0][1]
    np.testing.assert_array_equal(first_kwargs["sensor_poses_c2w"], poses)
    np.testing.assert_array_equal(first_kwargs["sensor_depths_m"], depths)
    assert len(first_kwargs["accumulated_points_world"]) == 0
    assert len(cumulative.points) > 0
    np.testing.assert_array_equal(cumulative.observation_count, np.asarray([1.0]))
    np.testing.assert_array_equal(cumulative.age, np.asarray([0.0]))

    cumulative.update(images, depth, poses[-1], poses, depths)
    second_kwargs = provider.calls[1][1]
    assert len(second_kwargs["accumulated_points_world"]) > 0
    assert len(second_kwargs["accumulated_confidence"]) > 0
    np.testing.assert_array_equal(cumulative.observation_count, np.asarray([2.0]))
    np.testing.assert_array_equal(cumulative.age, np.asarray([0.0]))

    translated_poses = poses.copy()
    translated_poses[:, 0, 3] = 1.0
    cumulative.update(
        images, depth, translated_poses[-1], translated_poses, depths
    )
    assert sorted(cumulative.observation_count.tolist()) == [1.0, 2.0]
    assert sorted(cumulative.age.tolist()) == [0.0, 1.0]

    cumulative.reset_stream_session()
    assert provider.reset_count == 1
    assert len(cumulative.points) > 0

    cumulative.reset()
    assert provider.reset_count == 2
    assert len(cumulative.points) == 0
    assert len(cumulative.observation_count) == 0
    assert len(cumulative.age) == 0


def test_cumulative_zplusm_state_only_forward_preserves_map_exactly():
    provider = _Provider()
    cumulative = CumulativeZPlusM(
        provider=provider,
        maximum_points=100,
        voxel_m=0.01,
        minimum_scale_matches=1,
        maximum_median_depth_error_m=0.01,
        maximum_p90_depth_error_m=0.01,
    )
    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    depth = np.full((4, 4), 2.0, dtype=np.float32)
    depths = np.stack([depth, depth])
    poses = np.stack([np.eye(4, dtype=np.float32)] * 2)
    cumulative.update(images, depth, poses[-1], poses, depths)
    before = {
        "points": cumulative.points.copy(),
        "colors": cumulative.colors.copy(),
        "confidence": cumulative.confidence.copy(),
        "observation_count": cumulative.observation_count.copy(),
        "last_observed_step": cumulative.last_observed_step.copy(),
        "step": cumulative.step,
    }

    runtime = cumulative.update(
        images,
        depth,
        poses[-1],
        poses,
        depths,
        commit_point_map=False,
    )

    assert len(provider.calls) == 2
    assert runtime["point_map_commit_requested"] is False
    np.testing.assert_array_equal(cumulative.points, before["points"])
    np.testing.assert_array_equal(cumulative.colors, before["colors"])
    np.testing.assert_array_equal(cumulative.confidence, before["confidence"])
    np.testing.assert_array_equal(
        cumulative.observation_count, before["observation_count"]
    )
    np.testing.assert_array_equal(
        cumulative.last_observed_step, before["last_observed_step"]
    )
    assert cumulative.step == before["step"]


def test_cumulative_zplusm_robust_affine_depth_removes_camera_axis_bias():
    provider = _Provider()

    def reconstruct(images, **kwargs):
        del images, kwargs
        points = np.zeros((2, 2, 3), dtype=np.float32)
        points[..., 2] = np.asarray(
            [[0.5, 1.0], [1.5, 2.0]], dtype=np.float32
        )
        return {
            "current_points_camera": points,
            "current_confidence": np.ones((2, 2), dtype=np.float32),
            "runtime": {"source": "affine_fake"},
        }

    provider.reconstruct = reconstruct
    cumulative = CumulativeZPlusM(
        provider=provider,
        maximum_points=100,
        voxel_m=0.01,
        minimum_scale_matches=1,
        maximum_median_depth_error_m=0.01,
        maximum_p90_depth_error_m=0.01,
    )
    predicted = np.asarray([[0.5, 1.0], [1.5, 2.0]], dtype=np.float32)
    depth = 2.0 * predicted + 0.2
    images = np.zeros((2, 2, 2, 3), dtype=np.uint8)
    depths = np.stack([depth, depth])
    poses = np.stack([np.eye(4, dtype=np.float32)] * 2)

    runtime = cumulative.update(images, depth, poses[-1], poses, depths)

    assert runtime["rgbd_depth_calibration"] == "robust_affine_depth"
    assert abs(runtime["rgbd_depth_scale"] - 2.0) < 1.0e-5
    assert abs(runtime["rgbd_depth_offset_m"] - 0.2) < 1.0e-5
    assert runtime["metric_depth_error_p90_m"] < 1.0e-5
