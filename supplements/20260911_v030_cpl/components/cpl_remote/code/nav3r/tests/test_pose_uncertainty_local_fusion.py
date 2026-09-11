from __future__ import annotations

from pathlib import Path

import torch

from nav3r.bridge.empirical_pose import perturb_camera_poses_empirical
from nav3r.bridge.pose_uncertainty import (
    calibrate_mass_preserving_pose_reliability,
    cumulative_pose_uncertainty,
    fuse_pose_reliability_into_confidence,
    pose_uncertainty_reliability,
)
from stream3r.models.components.aggregator.streamaggregator import STreamAggregator


ROOT = Path(__file__).resolve().parents[2]


def test_cumulative_pose_uncertainty_uses_root_sum_square() -> None:
    residuals = torch.tensor(
        [
            [
                [3.0, 4.0, 0.0, 0.0, 0.0, 12.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            ]
        ]
    )

    uncertainty = cumulative_pose_uncertainty(residuals)

    expected = torch.tensor([[[0.0, 0.0], [5.0, 12.0], [5.0, 13.0]]])
    torch.testing.assert_close(uncertainty, expected)


def test_pose_reliability_is_clean_identity_and_reference_half_life() -> None:
    uncertainty = torch.tensor(
        [[[0.0, 0.0], [2.0, 10.0], [20.0, 100.0]]]
    )

    reliability = pose_uncertainty_reliability(
        uncertainty,
        translation_reference=2.0,
        rotation_reference_deg=10.0,
        min_scale=0.2,
    )

    torch.testing.assert_close(reliability[0, 0], torch.tensor(1.0))
    torch.testing.assert_close(reliability[0, 1], torch.tensor(0.5))
    torch.testing.assert_close(reliability[0, 2], torch.tensor(0.2))


def test_confidence_fusion_preserves_clean_frames_and_attenuates_noisy_frames() -> None:
    base = torch.full((2, 3, 1), 0.8)
    uncertainty = torch.tensor([[[0.0, 0.0], [2.0, 10.0]]])

    effective, reliability = fuse_pose_reliability_into_confidence(
        base,
        uncertainty,
        translation_reference=2.0,
        rotation_reference_deg=10.0,
        min_scale=0.2,
    )

    torch.testing.assert_close(effective[0], base[0])
    torch.testing.assert_close(effective[1], base[1] * 0.5)
    torch.testing.assert_close(
        reliability.flatten(), torch.tensor([1.0, 0.5])
    )


def test_mass_preserving_fusion_redistributes_without_global_gate_drift() -> None:
    base = torch.full((3, 4, 1), 0.6)
    residual = torch.zeros_like(base)
    present = torch.ones_like(base)
    uncertainty = torch.tensor(
        [[[0.0, 0.0], [2.0, 10.0], [20.0, 100.0]]]
    )

    calibrated, reliability, relative_error = (
        calibrate_mass_preserving_pose_reliability(
            base,
            residual,
            present,
            uncertainty,
            translation_reference=2.0,
            rotation_reference_deg=10.0,
            min_scale=0.2,
        )
    )

    baseline = torch.sigmoid(torch.logit(base) + residual)
    torch.testing.assert_close(
        (calibrated * present).sum(),
        (baseline * present).sum(),
        rtol=1e-6,
        atol=1e-6,
    )
    assert float(relative_error) <= 1e-6
    torch.testing.assert_close(
        reliability.flatten(), torch.tensor([1.0, 0.5, 0.2])
    )
    frame_means = calibrated.reshape(1, 3, 4, 1).mean(dim=(2, 3))
    assert frame_means[0, 0] > frame_means[0, 1] > frame_means[0, 2]


def test_mass_preserving_fusion_has_bit_exact_zero_uncertainty_shortcut() -> None:
    torch.manual_seed(4)
    base = torch.rand(4, 5, 1).clamp(0.1, 0.9)
    residual = torch.randn_like(base)
    present = (torch.rand_like(base) > 0.2).to(base.dtype)

    calibrated, reliability, relative_error = (
        calibrate_mass_preserving_pose_reliability(
            base,
            residual,
            present,
            torch.zeros(2, 2, 2),
            translation_reference=2.0,
            rotation_reference_deg=10.0,
            min_scale=0.2,
        )
    )

    expected = torch.sigmoid(torch.logit(base) + residual)
    assert torch.equal(calibrated, expected)
    assert torch.equal(reliability, torch.ones_like(reliability))
    assert float(relative_error) == 0.0


def test_empirical_perturbation_returns_the_sampled_trajectory_uncertainty() -> None:
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(1, 3, 1, 1)
    residual_bank = torch.tensor(
        [
            [
                [3.0, 4.0, 0.0, 0.0, 0.0, 12.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 5.0],
            ]
        ]
    )

    perturbed, uncertainty = perturb_camera_poses_empirical(
        poses,
        residual_bank,
        probability=1.0,
        residual_scale=0.1,
        keep_first=True,
        return_uncertainty=True,
    )

    torch.testing.assert_close(perturbed[:, 0], poses[:, 0])
    torch.testing.assert_close(
        uncertainty,
        torch.tensor([[[0.0, 0.0], [0.5, 1.2], [0.5, 1.3]]]),
    )


def test_empirical_clean_shortcut_returns_zero_uncertainty() -> None:
    poses = torch.eye(4).reshape(1, 1, 4, 4).repeat(2, 3, 1, 1)
    residual_bank = torch.ones(1, 2, 6)

    output, uncertainty = perturb_camera_poses_empirical(
        poses,
        residual_bank,
        probability=0.0,
        residual_scale=0.1,
        return_uncertainty=True,
    )

    torch.testing.assert_close(output, poses)
    torch.testing.assert_close(uncertainty, torch.zeros(2, 3, 2))


def test_zero_uncertainty_is_bit_exact_for_the_real_aggregator() -> None:
    common = {
        "img_size": 4,
        "patch_size": 2,
        "embed_dim": 8,
        "depth": 1,
        "num_heads": 2,
        "mlp_ratio": 2.0,
        "num_register_tokens": 1,
        "patch_embed": "conv",
        "in_chans": 3,
        "hint_in_chans": 3,
        "local_hint_fusion": True,
        "local_hint_hidden_dim": 8,
        "aa_order": ["frame", "global"],
        "aa_block_size": 1,
        "qk_norm": True,
        "rope_freq": 100,
    }
    torch.manual_seed(1)
    original = STreamAggregator(**common, pose_uncertainty_fusion=False).eval()
    candidate = STreamAggregator(
        **common,
        pose_uncertainty_fusion=True,
        pose_uncertainty_mass_preserving=True,
        pose_uncertainty_translation_reference=2.0,
        pose_uncertainty_rotation_reference_deg=10.0,
    ).eval()
    candidate.load_state_dict(original.state_dict(), strict=True)
    images = torch.rand(1, 2, 3, 4, 4)
    hints = torch.rand(1, 2, 3, 4, 4)
    hints[:, :, 1] = (hints[:, :, 1] > 0.3).float()

    with torch.no_grad():
        original_outputs, _ = original(
            images, mode="full", hint_channels=hints
        )
        candidate_outputs, _ = candidate(
            images,
            mode="full",
            hint_channels=hints,
            pose_uncertainty=torch.zeros(1, 2, 2),
        )

    for original_output, candidate_output in zip(
        original_outputs, candidate_outputs
    ):
        torch.testing.assert_close(
            candidate_output,
            original_output,
            atol=0,
            rtol=0,
        )


def test_phase3_launcher_plumbs_the_same_uncertainty_contract_to_net_and_module() -> None:
    launcher = (ROOT / "scripts" / "run_phase3_optimization.sh").read_text(
        encoding="utf-8"
    )
    for key in (
        "pose_uncertainty_fusion",
        "pose_uncertainty_mass_preserving",
        "pose_uncertainty_translation_reference",
        "pose_uncertainty_rotation_reference_deg",
        "pose_uncertainty_min_scale",
    ):
        assert f'model.net.{key}=' in launcher
        assert f'model.nav3r_{key}=' in launcher
