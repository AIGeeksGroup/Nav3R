import torch

from nav3r.bridge.geometry import rasterize_sparse_depth
from nav3r.bridge.adaptive_depth import resolve_adaptive_depth_bounds
from nav3r.bridge.pose_noise import perturb_camera_poses
from nav3r.bridge.pose_uncertainty import uncertainty_aware_hint_gate


def test_confidence_follows_nearest_point_in_z_buffer() -> None:
    points = torch.tensor(
        [
            [0.2, 0.2, 1.0],  # pixel (0,0), nearest
            [0.4, 0.4, 2.0],  # pixel (0,0), farther but more confident
            [1.2, 0.2, 1.0],  # pixel (1,0)
        ]
    )
    weights = torch.tensor([0.3, 0.9, 0.8])
    depth, mask, confidence = rasterize_sparse_depth(
        points_world=points,
        intrinsics=torch.eye(3),
        pose_c2w=torch.eye(4),
        image_hw=(3, 3),
        point_weights=weights,
        return_confidence=True,
    )
    assert mask[0, 0] and mask[0, 1]
    torch.testing.assert_close(depth[0, 0], torch.tensor(1.0))
    torch.testing.assert_close(confidence[0, 0], torch.tensor(0.3))
    torch.testing.assert_close(confidence[0, 1], torch.tensor(0.8))
    assert confidence[2, 2] == 0


def test_adaptive_bounds_scale_with_anchor_baseline_and_clamp() -> None:
    pose0 = torch.eye(4)
    pose1 = torch.eye(4)
    pose1[:3, 3] = torch.tensor([3.0, 0.0, 0.0])
    near, far, baseline, scale = resolve_adaptive_depth_bounds(
        pose0,
        pose1,
        near=0.5,
        far=20.0,
        enabled=True,
        reference_baseline=1.0,
        min_scale=0.5,
        max_scale=2.0,
        lower_ratio=0.0,
        upper_ratio=float("inf"),
    )
    assert (near, far, baseline, scale) == (1.0, 40.0, 3.0, 2.0)


def test_adaptive_bounds_keep_fixed_range_inside_deadband() -> None:
    pose0 = torch.eye(4)
    pose1 = torch.eye(4)
    pose1[0, 3] = 5.0
    near, far, baseline, scale = resolve_adaptive_depth_bounds(
        pose0,
        pose1,
        near=0.5,
        far=20.0,
        enabled=True,
        reference_baseline=4.5,
        min_scale=0.5,
        max_scale=2.0,
        lower_ratio=0.6,
        upper_ratio=1.8,
    )
    assert (near, far, baseline, scale) == (0.5, 20.0, 5.0, 1.0)


def test_pose_noise_is_deterministic_keeps_reference_and_stays_on_se3() -> None:
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(2, 4, 1, 1)
    poses[:, :, 0, 3] = torch.arange(4)
    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)
    noisy_a = perturb_camera_poses(
        poses,
        translation_std=0.05,
        rotation_std_deg=2.0,
        probability=1.0,
        generator=generator_a,
    )
    noisy_b = perturb_camera_poses(
        poses,
        translation_std=0.05,
        rotation_std_deg=2.0,
        probability=1.0,
        generator=generator_b,
    )
    torch.testing.assert_close(noisy_a, noisy_b)
    torch.testing.assert_close(noisy_a[:, 0], poses[:, 0])
    assert not torch.allclose(noisy_a[:, 1:], poses[:, 1:])
    determinants = torch.linalg.det(noisy_a[..., :3, :3])
    torch.testing.assert_close(determinants, torch.ones_like(determinants), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(noisy_a[..., 3, 3], torch.ones_like(noisy_a[..., 3, 3]))


def test_pose_noise_probability_zero_is_identity() -> None:
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 3, 1, 1)
    noisy = perturb_camera_poses(
        poses,
        translation_std=1.0,
        rotation_std_deg=30.0,
        probability=0.0,
    )
    torch.testing.assert_close(noisy, poses)


def test_uncertainty_gate_is_identity_when_clean_and_attenuates_known_noise() -> None:
    clean_gate, clean_scale = uncertainty_aware_hint_gate(
        0.005, translation_std=0.0, rotation_std_deg=0.0
    )
    noisy_gate, noisy_scale = uncertainty_aware_hint_gate(
        0.005, translation_std=0.02, rotation_std_deg=1.0
    )
    assert clean_gate == 0.005 and clean_scale == 1.0
    assert 0.0029 < noisy_gate < 0.0031
    assert 0.60 < noisy_scale < 0.61
