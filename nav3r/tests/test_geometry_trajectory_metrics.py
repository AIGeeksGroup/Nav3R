import torch

from nav3r.consistency import geometry_trajectory_consistency_metrics


def _trajectory() -> torch.Tensor:
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 4, 1, 1)
    poses[0, :, 0, 3] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    return poses


def test_geometry_trajectory_removes_global_se3_gauge() -> None:
    gt = _trajectory()
    global_transform = torch.eye(4)
    global_transform[:3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    global_transform[:3, 3] = torch.tensor([4.0, -2.0, 1.0])
    prediction = global_transform.reshape(1, 1, 4, 4) @ gt
    metrics = geometry_trajectory_consistency_metrics(prediction, gt)
    assert metrics["geometry_trajectory_ate_sim3"] < 1e-6
    assert metrics["geometry_trajectory_rpe_translation"] < 1e-6
    assert metrics["geometry_trajectory_rpe_rotation_deg"] < 1e-6
    assert metrics["geometry_trajectory_log_scale_drift"] < 1e-6
    assert metrics["geometry_trajectory_global_log_scale_error"] < 1e-6


def test_geometry_trajectory_detects_relative_pose_error() -> None:
    gt = _trajectory()
    prediction = gt.clone()
    prediction[0, 2, 1, 3] += 0.5
    metrics = geometry_trajectory_consistency_metrics(prediction, gt)
    assert metrics["geometry_trajectory_ate_sim3"] > 0
    assert metrics["geometry_trajectory_rpe_translation"] > 0
