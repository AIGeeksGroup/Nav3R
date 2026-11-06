from __future__ import annotations

import numpy as np

from nav3r.navigation.objectnav_online import (
    CumulativeRGBDMap,
    RGBDMapConfig,
    objectnav_metrics,
    opengl_c2w_to_opencv_w2c,
    review_objectnav_action,
)
from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
from nav3r.integration.sonata_bridge import prepare_sonata_from_ptv3_point_dict


def test_cumulative_rgbd_map_uses_rgb_depth_pose_only() -> None:
    mapper = CumulativeRGBDMap(
        RGBDMapConfig(pixel_stride=2, voxel_size_m=0.05, maximum_voxels=1024)
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    depth = np.ones((8, 8), dtype=np.float32)
    first = mapper.update(rgb, depth, np.eye(4, dtype=np.float32))
    shifted = np.eye(4, dtype=np.float32)
    shifted[0, 3] = 0.25
    second = mapper.update(rgb, depth, shifted)
    points, colors, confidence = mapper.arrays()
    assert first["valid_depth_samples"] == 16
    assert second["cumulative_voxels"] >= first["cumulative_voxels"]
    assert points.shape[1] == 3 and colors.shape == points.shape
    assert np.all(confidence == 1)


def test_opengl_pose_conversion_has_forward_positive_z() -> None:
    w2c = opengl_c2w_to_opencv_w2c(np.eye(4, dtype=np.float32))
    point_world = np.asarray([0.0, 0.0, -2.0, 1.0], dtype=np.float32)
    point_cv = w2c @ point_world
    assert np.allclose(point_cv[:3], [0.0, 0.0, 2.0])


def test_ptv3_review_blocks_unsafe_forward_without_goal_input() -> None:
    depth = np.full((12, 12), 2.0, dtype=np.float32)
    depth[4:10, 4:8] = 0.2
    review = review_objectnav_action(
        raw_action="MOVE_FORWARD",
        depth_m=depth,
        step_index=20,
        previous_collision=False,
        pose_visit_count=1,
        ptv3_summary={"valid": True},
        scene_change=0.01,
    )
    assert review["approved_action"] in {"TURN_LEFT", "TURN_RIGHT"}
    assert review["goal_coordinates_used"] is False


def test_ptv3_review_requires_context_before_early_stop_override() -> None:
    depth = np.ones((12, 12), dtype=np.float32)
    without_ptv3 = review_objectnav_action(
        raw_action="STOP",
        depth_m=depth,
        step_index=1,
        previous_collision=False,
        pose_visit_count=1,
        ptv3_summary={"valid": False},
        scene_change=None,
    )
    with_ptv3 = review_objectnav_action(
        raw_action="STOP",
        depth_m=depth,
        step_index=1,
        previous_collision=False,
        pose_visit_count=1,
        ptv3_summary={"valid": True},
        scene_change=0.1,
    )
    assert without_ptv3["approved_action"] == "STOP"
    assert with_ptv3["approved_action"] != "STOP"


def test_objectnav_metrics_match_stop_sensitive_habitat_definition() -> None:
    passed = objectnav_metrics(
        initial_distance_m=4.0,
        final_distance_m=0.05,
        path_length_m=5.0,
        stop_called=True,
        success_distance_m=0.1,
    )
    no_stop = objectnav_metrics(
        initial_distance_m=4.0,
        final_distance_m=0.05,
        path_length_m=5.0,
        stop_called=False,
        success_distance_m=0.1,
    )
    assert passed["success"] == 1.0
    assert np.isclose(passed["spl"], 0.8)
    assert np.isclose(passed["soft_spl"], (1.0 - 0.05 / 4.0) * 0.8)
    assert no_stop["success"] == 0.0
    assert no_stop["spl"] == 0.0
    assert no_stop["soft_spl"] == passed["soft_spl"]


def test_online_ptv3_input_is_converted_to_sonata_nine_channels() -> None:
    rng = np.random.default_rng(20260814)
    coord = rng.normal(size=(32, 3)).astype(np.float32)
    confidence = np.ones(32, dtype=np.float32)
    canonical = {
        "coord": coord,
        "feat": rng.uniform(-1.0, 1.0, size=(32, 6)).astype(np.float32),
        "batch": np.zeros(32, dtype=np.int64),
        "offset": np.asarray([32], dtype=np.int64),
        "confidence": confidence,
        "confidence_feature": confidence,
        "metadata": {"schema": "nav3r-ptv3-input/v1"},
    }
    sonata = prepare_sonata_from_ptv3_point_dict(
        canonical,
        config=PTV3PreprocessConfig(min_points=8),
    )
    assert sonata["feat"].shape == (32, 9)
    assert sonata["agent_coord"].shape == (32, 3)
    assert sonata["metadata"]["schema"] == "nav3r-sonata-input/v1"
    assert sonata["metadata"]["backbone_feature_schema"][-3:] == [
        "normal_x",
        "normal_y",
        "normal_z",
    ]
