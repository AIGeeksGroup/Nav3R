import json
from pathlib import Path

import pytest
import torch

from nav3r.bridge.empirical_pose import (
    load_pose_residual_bank,
    perturb_camera_poses_empirical,
)
from nav3r.consistency import (
    depth_pose_to_world_points,
    depth_global_scale_loss,
    depth_scale_consistency_loss,
    depth_scale_metrics,
    deterministic_median,
    global_pose_consistency_loss,
    point_coverage_consistency_loss,
    points_to_first_camera_frame,
    relative_pose_residual_records,
    trajectory_consistency_metrics,
    surface_normal_consistency_loss,
)
from stream3r.models.components.aggregator.streamaggregator import STreamAggregator
from stream3r.models.components.utils.pose_enc import extri_intri_to_pose_encoding


def test_deterministic_median_matches_torch_value_and_backpropagates() -> None:
    values = torch.tensor(
        [[5.0, 4.0], [1.0, 3.0], [2.0, 2.0], [9.0, 1.0]],
        requires_grad=True,
    )

    result = deterministic_median(values, dim=0)

    assert torch.equal(result, torch.median(values, dim=0).values)
    result.sum().backward()
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def _trajectory() -> torch.Tensor:
    poses = torch.eye(4).repeat(1, 3, 1, 1)
    poses[0, :, 0, 3] = torch.tensor([0.0, 1.0, 2.0])
    return poses


def _encode_c2w(poses_c2w: torch.Tensor) -> torch.Tensor:
    w2c = torch.linalg.inv(poses_c2w)[..., :3, :]
    intrinsics = torch.eye(3).repeat(*poses_c2w.shape[:2], 1, 1)
    intrinsics[..., 0, 0] = 100.0
    intrinsics[..., 1, 1] = 100.0
    return extri_intri_to_pose_encoding(
        w2c, intrinsics, image_size_hw=(20, 20), pose_encoding_type="absT_quaR_FoV"
    )


def test_global_pose_consistency_is_scale_invariant_and_detects_shape_error() -> None:
    gt = _trajectory()
    identical = global_pose_consistency_loss(_encode_c2w(gt), gt)
    assert float(identical["total"]) < 1e-5

    scaled = gt.clone()
    scaled[..., :3, 3] *= 3.0
    scaled_loss = global_pose_consistency_loss(_encode_c2w(scaled), gt)
    assert float(scaled_loss["total"]) < 1e-5
    assert float(scaled_loss["global_scale"]) == pytest.approx(1.098612, abs=1e-5)
    scaled_absolute = global_pose_consistency_loss(
        _encode_c2w(scaled), gt, global_scale_weight=1.0
    )
    assert float(scaled_absolute["total"]) == pytest.approx(1.098612, abs=1e-5)

    bent = scaled.clone()
    bent[0, 2, 1, 3] = 1.0
    bent_loss = global_pose_consistency_loss(_encode_c2w(bent), gt)
    assert float(bent_loss["translation"]) > 0.01

    drifting = gt.clone()
    drifting[0, 2, 0, 3] = 4.0
    drift_loss = global_pose_consistency_loss(_encode_c2w(drifting), gt)
    assert float(drift_loss["scale_drift"]) > 0.1
    without_drift = global_pose_consistency_loss(
        _encode_c2w(drifting), gt, scale_drift_weight=0.0
    )
    assert torch.allclose(
        without_drift["total"],
        without_drift["translation"] + without_drift["rotation"],
    )
    with pytest.raises(ValueError, match="non-negative"):
        global_pose_consistency_loss(
            _encode_c2w(drifting), gt, scale_drift_weight=-0.1
        )


def test_point_coverage_loss_detects_collapsed_point_map() -> None:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 4),
        torch.linspace(-1.0, 1.0, 4),
        indexing="ij",
    )
    frame = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)
    gt = frame[None, None].repeat(1, 2, 1, 1, 1)
    valid = torch.ones(gt.shape[:-1], dtype=torch.bool)
    exact = point_coverage_consistency_loss(gt, gt, valid, max_points=32)
    assert float(exact) < 1e-6

    z_shift = torch.tensor([0.0, 0.0, 7.0])
    scaled_shifted = (gt * 3.0 + z_shift).requires_grad_()
    invariant = point_coverage_consistency_loss(
        scaled_shifted, gt, valid, max_points=32
    )
    assert float(invariant.detach()) < 1e-5
    invariant.backward()
    assert scaled_shifted.grad is not None
    assert torch.isfinite(scaled_shifted.grad).all()

    collapsed = gt.clone()
    collapsed[:] = collapsed[:, :, :1, :1]
    loss = point_coverage_consistency_loss(collapsed, gt, valid, max_points=32)
    assert float(loss) > 0.1

    origin_exact = point_coverage_consistency_loss(
        gt, gt, valid, max_points=32, normalization_mode="origin_scale"
    )
    assert float(origin_exact) < 1e-6
    with pytest.raises(ValueError, match="normalization_mode"):
        point_coverage_consistency_loss(
            gt, gt, valid, max_points=32, normalization_mode="unknown"
        )

    line = torch.zeros(1, 1, 4, 8, 3)
    line[..., 0] = torch.arange(32, dtype=torch.float32).reshape(1, 1, 4, 8)
    incomplete = line.clone().requires_grad_()
    with torch.no_grad():
        incomplete[..., -1, -1, 0] = 100.0
    line_valid = torch.ones(line.shape[:-1], dtype=torch.bool)
    one_sided = point_coverage_consistency_loss(
        incomplete,
        line,
        line_valid,
        max_points=32,
        normalization_mode="origin_scale",
        direction="completion",
    )
    bidirectional = point_coverage_consistency_loss(
        incomplete,
        line,
        line_valid,
        max_points=32,
        normalization_mode="origin_scale",
        direction="bidirectional",
    )
    assert float(bidirectional.detach()) > float(one_sided.detach())
    bidirectional.backward()
    assert incomplete.grad is not None
    assert torch.isfinite(incomplete.grad).all()
    with pytest.raises(ValueError, match="direction"):
        point_coverage_consistency_loss(
            line, line, line_valid, max_points=32, direction="unknown"
        )


def test_surface_normal_loss_matches_plane_and_detects_warp() -> None:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 5),
        torch.linspace(-1.0, 1.0, 5),
        indexing="ij",
    )
    plane = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)[None, None]
    valid = torch.ones(plane.shape[:-1], dtype=torch.bool)
    exact = plane.clone().requires_grad_()
    exact_loss = surface_normal_consistency_loss(exact, plane, valid)
    assert float(exact_loss.detach()) < 1e-6
    exact_loss.backward()
    assert exact.grad is not None

    warped = plane.clone()
    warped[..., 2] = warped[..., 0] ** 2
    assert float(surface_normal_consistency_loss(warped, plane, valid)) > 0.05


def test_depth_pose_unprojection_matches_camera_centers() -> None:
    poses = _trajectory()
    depth = torch.ones(1, 3, 20, 20, 1)
    points = depth_pose_to_world_points(depth, _encode_c2w(poses))
    expected = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [2.0, 0.0, 1.0]]
    )
    assert points.shape == (1, 3, 20, 20, 3)
    assert torch.allclose(points[0, :, 10, 10], expected, atol=1e-5)


def test_first_camera_frame_removes_only_global_pose_gauge() -> None:
    poses = torch.eye(4).repeat(1, 2, 1, 1)
    poses[0, 0, :3, 3] = torch.tensor([10.0, -2.0, 3.0])
    poses[0, 1, :3, 3] = torch.tensor([12.0, -2.0, 3.0])
    local = torch.tensor(
        [[[[[0.0, 0.0, 1.0]]], [[[2.0, 0.0, 1.0]]]]]
    )
    world = local + poses[:, :1, None, None, :3, 3]

    anchored = points_to_first_camera_frame(world, poses)

    assert torch.allclose(anchored, local)
    scaled = points_to_first_camera_frame(world * 2.0, poses)
    assert not torch.allclose(scaled, local)


def test_depth_scale_consistency_ignores_global_scale_but_detects_drift() -> None:
    gt = torch.ones(1, 3, 8, 8)
    valid = torch.ones_like(gt, dtype=torch.bool)
    constant = (gt * 2.0).unsqueeze(-1)
    assert float(depth_scale_consistency_loss(constant, gt, valid)) < 1e-6
    assert float(depth_global_scale_loss(constant, gt, valid)) == pytest.approx(
        0.693147, abs=1e-5
    )
    constant_metrics = depth_scale_metrics(constant, gt, valid)
    assert constant_metrics["depth_scale_consistency"] < 1e-6
    assert constant_metrics["depth_global_log_scale_error"] == pytest.approx(
        0.693147, abs=1e-5
    )
    assert constant_metrics["depth_global_scale_ratio"] == pytest.approx(2.0)

    drifting = gt.clone()
    drifting[:, 1] *= 2.0
    drifting[:, 2] *= 4.0
    assert float(depth_scale_consistency_loss(drifting.unsqueeze(-1), gt, valid)) > 0.1


def test_trajectory_metrics_and_residual_records_are_zero_for_exact_pose() -> None:
    gt = _trajectory()
    encoded = _encode_c2w(gt)
    metrics = trajectory_consistency_metrics(encoded, gt)
    assert metrics["trajectory_ate_sim3"] < 1e-6
    assert metrics["trajectory_rpe_translation"] < 1e-6
    assert metrics["trajectory_rpe_rotation_deg"] < 1e-6
    assert metrics["trajectory_global_log_scale_error"] < 1e-6
    assert metrics["trajectory_global_scale_ratio"] == pytest.approx(1.0)
    residuals = relative_pose_residual_records(encoded, gt)
    assert len(residuals) == 2
    assert max(abs(x) for item in residuals for x in item["translation"]) < 1e-6

    scaled = gt.clone()
    scaled[..., :3, 3] *= 3.0
    scaled_metrics = trajectory_consistency_metrics(_encode_c2w(scaled), gt)
    assert scaled_metrics["trajectory_global_log_scale_error"] == pytest.approx(
        1.098612, abs=1e-5
    )
    assert scaled_metrics["trajectory_global_scale_ratio"] == pytest.approx(3.0)


def test_empirical_pose_residuals_accumulate_and_loader_validates(tmp_path: Path) -> None:
    bank_path = tmp_path / "bank.json"
    bank_path.write_text(
        json.dumps(
            {
                "residuals": [
                    {
                        "translation": [0.1, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 0.0, 0.0],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    bank = load_pose_residual_bank(str(bank_path))
    perturbed = perturb_camera_poses_empirical(
        _trajectory(), bank, probability=1.0, residual_scale=1.0
    )
    assert torch.allclose(
        perturbed[0, :, 0, 3], torch.tensor([0.0, 1.1, 2.2]), atol=1e-5
    )

    bank_path.write_text(json.dumps({"residuals": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_pose_residual_bank(str(bank_path))


def test_empirical_pose_trajectory_sampling_preserves_recorded_order(
    tmp_path: Path,
) -> None:
    bank_path = tmp_path / "trajectory_bank.json"
    bank_path.write_text(
        json.dumps(
            {
                "residuals": [
                    {
                        "scene_id": "calibration-scene",
                        "translation": [0.1, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 0.0, 0.0],
                    },
                    {
                        "scene_id": "calibration-scene",
                        "translation": [0.2, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 0.0, 0.0],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    bank = load_pose_residual_bank(str(bank_path), sampling_mode="trajectory")
    assert bank.shape == (1, 2, 6)
    perturbed = perturb_camera_poses_empirical(
        _trajectory(), bank, probability=1.0, residual_scale=1.0
    )
    assert torch.allclose(
        perturbed[0, :, 0, 3], torch.tensor([0.0, 1.1, 2.3]), atol=1e-5
    )


def test_training_can_match_trajectory_residual_sampling_without_changing_default() -> None:
    module_source = Path(
        "stream3r/models/multiview_dust3r_module.py"
    ).read_text(encoding="utf-8")
    config_source = Path("configs/experiment/nav3r/nav3r.yaml").read_text(
        encoding="utf-8"
    )
    runner_source = Path("scripts/run_phase3_optimization.sh").read_text(
        encoding="utf-8"
    )
    assert 'nav3r_pose_residual_sampling: str = "iid"' in module_source
    assert "sampling_mode=nav3r_pose_residual_sampling" in module_source
    assert "nav3r_pose_residual_sampling: iid" in config_source
    assert 'PHASE3_POSE_RESIDUAL_SAMPLING:-iid' in runner_source
    assert 'model.nav3r_pose_residual_sampling="${POSE_RESIDUAL_SAMPLING}"' in runner_source


def test_local_confidence_gate_changes_patchwise_strength() -> None:
    model = STreamAggregator(
        img_size=28,
        patch_size=14,
        embed_dim=16,
        depth=1,
        num_heads=2,
        mlp_ratio=2.0,
        num_register_tokens=1,
        patch_embed="conv",
        hint_in_chans=3,
        hint_adapter_init_scale=0.1,
        local_hint_fusion=True,
        local_hint_hidden_dim=8,
    ).eval()
    images = torch.rand(1, 1, 3, 28, 28)
    hints = torch.ones(1, 1, 3, 28, 28)
    hints[:, :, 2] = 0.25
    with torch.no_grad():
        model(images, hint_channels=hints)
    low_gate = float(model.last_hint_local_gate_mean)
    hints[:, :, 2] = 0.75
    with torch.no_grad():
        model(images, hint_channels=hints)
    high_gate = float(model.last_hint_local_gate_mean)
    assert low_gate == pytest.approx(0.5, abs=1e-4)
    assert high_gate == pytest.approx(1.5, abs=1e-4)
