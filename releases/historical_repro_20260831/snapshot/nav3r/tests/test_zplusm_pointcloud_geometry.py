from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[2] / "scripts" / "evaluate_zplusm_pointcloud_geometry.py"
SPEC = importlib.util.spec_from_file_location("evaluate_zplusm_pointcloud_geometry", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_unproject_depth_respects_opengl_camera_convention() -> None:
    depth = np.asarray([[2.0]], dtype=np.float32)
    intrinsics = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4, dtype=np.float32)
    points = MODULE.unproject_depth_to_world(depth, intrinsics, pose, stride=1)
    np.testing.assert_allclose(points, [[0.0, 0.0, -2.0]], atol=1e-7)


def test_apply_sim3_and_symmetric_metrics_are_exact() -> None:
    source = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] *= 2.0
    matrix[:3, 3] = [1.0, 2.0, 3.0]
    target = MODULE.apply_sim3(source, matrix)
    np.testing.assert_allclose(target, [[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]])
    metrics = MODULE.symmetric_geometry_metrics(target, target)
    assert metrics["accuracy_m"]["mean"] == 0.0
    assert metrics["completeness_m"]["mean"] == 0.0
    assert metrics["thresholds"]["0.05m"]["fscore"] == 1.0


def test_voxel_downsample_averages_each_voxel() -> None:
    points = np.asarray(
        [[0.00, 0.00, 0.00], [0.01, 0.00, 0.00], [0.20, 0.00, 0.00]],
        dtype=np.float32,
    )
    output = MODULE.voxel_downsample(points, 0.05)
    np.testing.assert_allclose(output, [[0.005, 0.0, 0.0], [0.2, 0.0, 0.0]], atol=1e-7)
