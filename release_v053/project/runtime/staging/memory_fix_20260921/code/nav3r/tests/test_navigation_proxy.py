import numpy as np

from nav3r.navigation.proxy import (
    align_points_from_trajectories,
    astar_path,
    dilate_mask,
    largest_free_component,
    navigation_points_from_artifact,
    point_cloud_to_grid,
)


def test_trajectory_alignment_removes_global_similarity() -> None:
    target = np.eye(4)[None].repeat(3, axis=0)
    target[:, 0, 3] = [0.0, 1.0, 2.0]
    source = target.copy()
    source[:, :3, 3] = source[:, :3, 3] * 2.0 + np.array([5.0, 0.0, -3.0])
    points = np.array([[5.0, 0.0, -3.0], [7.0, 0.0, -3.0]])
    aligned = align_points_from_trajectories(points, source, target)
    assert np.allclose(aligned, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-6)


def test_astar_routes_around_obstacle_and_reports_disconnection() -> None:
    free = np.ones((7, 7), dtype=bool)
    free[3, :6] = False
    path = astar_path(free, (1, 1), (5, 5))
    assert path is not None
    assert all(free[cell] for cell in path)
    free[3, 6] = False
    assert astar_path(free, (1, 1), (5, 5)) is None


def test_largest_component_and_obstacle_dilation() -> None:
    free = np.zeros((6, 6), dtype=bool)
    free[0, 0] = True
    free[2:5, 2:5] = True
    largest = largest_free_component(free)
    assert int(largest.sum()) == 9
    obstacle = np.zeros((5, 5), dtype=bool)
    obstacle[2, 2] = True
    assert int(dilate_mask(obstacle, 1).sum()) == 5


def test_point_cloud_grid_marks_floor_and_agent_sized_obstacle() -> None:
    floor = []
    for x in np.linspace(0.05, 1.95, 20):
        for z in np.linspace(0.05, 1.95, 20):
            floor.append([x, 2.0, z])
    obstacle = [[1.0, y, 1.0] for y in np.linspace(0.6, 1.7, 20)]
    points = np.asarray(floor + obstacle, dtype=np.float32)
    free, occupied, floor_y = point_cloud_to_grid(
        points,
        bounds_xz=(0.0, 2.0, 0.0, 2.0),
        resolution=0.1,
        agent_radius=0.0,
    )
    assert floor_y == 2.0
    assert occupied[10, 10]
    assert not free[10, 10]
    assert free[1, 1]


def test_navigation_prefers_metric_geometry_without_second_alignment() -> None:
    poses = np.eye(4)[None].repeat(2, axis=0)
    poses[:, 0, 3] = [0.0, 1.0]
    data = {
        "masks_all": np.ones((1, 1, 2), dtype=bool),
        "pts_all": np.full((1, 1, 2, 3), 99.0),
        "pts_gt_all": np.full((1, 1, 2, 3), 88.0),
        "metric_pts_all": np.asarray([[[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]]),
        "metric_pts_gt_all": np.asarray([[[[0.1, 1.1, 2.1], [3.1, 4.1, 5.1]]]]),
        "geometry_camera_poses_c2w": poses,
        "camera_poses_c2w": poses,
    }
    pred, target, metadata = navigation_points_from_artifact(data)
    np.testing.assert_allclose(pred, data["metric_pts_all"].reshape(-1, 3))
    np.testing.assert_allclose(target, data["metric_pts_gt_all"].reshape(-1, 3))
    assert metadata == {
        "metric_geometry_used": True,
        "trajectory_sim3_aligned": False,
        "trajectory_alignment_source": None,
    }


def test_legacy_navigation_alignment_prefers_actual_geometry_trajectory() -> None:
    target_poses = np.eye(4)[None].repeat(2, axis=0)
    target_poses[:, 0, 3] = [0.0, 1.0]
    geometry_poses = target_poses.copy()
    predicted_poses = target_poses.copy()
    predicted_poses[:, 0, 3] = [0.0, 10.0]
    data = {
        "masks_all": np.ones((1, 1, 2), dtype=bool),
        "pts_all": np.asarray([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]]),
        "pts_gt_all": np.asarray([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]]),
        "geometry_camera_poses_c2w": geometry_poses,
        "predicted_camera_poses_c2w": predicted_poses,
        "camera_poses_c2w": target_poses,
    }
    pred, _, metadata = navigation_points_from_artifact(data)
    np.testing.assert_allclose(pred, data["pts_all"].reshape(-1, 3), atol=1e-6)
    assert metadata["trajectory_alignment_source"] == "geometry_camera_poses_c2w"
