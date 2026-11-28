import numpy as np

from nav3r.integration.zplusm_calibration import (
    reproject_zplusm_depth_with_known_cameras,
    select_multiview_consistent_points,
    select_spatial_coverage_points,
)


def test_reproject_uses_zplusm_depth_and_known_camera_rays():
    predicted_pose = np.eye(4, dtype=np.float64)[None]
    known_pose = np.eye(4, dtype=np.float64)[None]
    known_intrinsics = np.asarray([[[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]]])
    # Four OpenCV-camera points with depth 2 m. X/Y are intentionally wrong:
    # calibrated rays must depend only on pixel coordinates and supplied K.
    source = np.asarray(
        [[9.0, 9.0, 2.0], [9.0, 9.0, 2.0], [9.0, 9.0, 2.0], [9.0, 9.0, 2.0]],
        dtype=np.float64,
    )
    calibrated, valid = reproject_zplusm_depth_with_known_cameras(
        source,
        predicted_pose,
        known_pose,
        known_intrinsics,
        pointmap_height=2,
        pointmap_width=2,
        metric_scale=1.0,
    )
    expected = np.asarray(
        [[-0.5, 0.5, -2.0], [0.5, 0.5, -2.0], [-0.5, -0.5, -2.0], [0.5, -0.5, -2.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(calibrated, expected)
    assert valid.all()


def test_spatial_coverage_retains_distant_regions():
    points = np.asarray(
        [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    confidence = np.asarray([10.0, 1.0, 2.0, 3.0], dtype=np.float32)
    selected = select_spatial_coverage_points(points, confidence, 3, initial_voxel_m=0.03)
    np.testing.assert_array_equal(selected, np.asarray([0, 2, 3]))


def test_reproject_accepts_independent_per_view_metric_scales():
    predicted_poses = np.repeat(np.eye(4, dtype=np.float64)[None], 2, axis=0)
    known_poses = predicted_poses.copy()
    known_intrinsics = np.repeat(np.eye(3, dtype=np.float64)[None], 2, axis=0)
    points = np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    calibrated, valid = reproject_zplusm_depth_with_known_cameras(
        points,
        predicted_poses,
        known_poses,
        known_intrinsics,
        pointmap_height=1,
        pointmap_width=1,
        metric_scale=np.asarray([2.0, 3.0]),
    )
    np.testing.assert_allclose(calibrated[:, 2], np.asarray([-2.0, -3.0]))
    assert valid.all()


def test_multiview_consistency_rejects_single_view_voxels():
    points = np.asarray(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    selected = select_multiview_consistent_points(
        points,
        np.asarray([0, 1, 0]),
        voxel_m=0.05,
        minimum_view_support=2,
    )
    np.testing.assert_array_equal(selected, np.asarray([0, 1]))
