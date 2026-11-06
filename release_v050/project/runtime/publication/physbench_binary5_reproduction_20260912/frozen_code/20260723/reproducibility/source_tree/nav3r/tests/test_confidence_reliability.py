import math

import pytest
import torch

from nav3r.confidence import (
    confidence_error_summary,
    hint_depth_reliability_metrics,
    local_gate_calibration_loss,
)


def test_confidence_error_summary_rewards_useful_ranking() -> None:
    confidence = torch.tensor([0.1, 0.3, 0.7, 0.9])
    error = torch.tensor([0.8, 0.6, 0.2, 0.1])
    summary = confidence_error_summary(confidence, error, torch.ones(4, dtype=torch.bool))

    assert summary["count"].item() == 4
    assert summary["low_confidence_error"].item() == pytest.approx(0.8)
    assert summary["high_confidence_error"].item() == pytest.approx(0.1)
    assert summary["high_minus_low_error"].item() == pytest.approx(-0.7)
    assert summary["confidence_error_correlation"].item() < -0.9


def test_hint_reliability_uses_relative_log_error_and_local_patches() -> None:
    hints = torch.zeros(1, 1, 3, 2, 2)
    hints[:, :, 0] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    hints[:, :, 1] = 1.0
    hints[:, :, 2] = torch.tensor([[0.1, 0.3], [0.7, 0.9]])
    gt = torch.tensor([[[[2.0, 3.0], [3.3, 4.0]]]])
    gate = torch.tensor([[[0.2], [0.6], [1.4], [1.8]]])

    metrics = hint_depth_reliability_metrics(
        hints, gt, patch_size=1, local_gate=gate
    )

    assert metrics["hint_count"].item() == 4
    assert metrics["hint_high_minus_low_error"].item() < 0
    assert metrics["local_gate_high_minus_low_error"].item() < 0
    assert metrics["local_gate_confidence_error_correlation"].item() < 0


def test_hint_reliability_ignores_missing_and_invalid_depth() -> None:
    hints = torch.zeros(1, 1, 3, 2, 2)
    hints[:, :, 0] = 1.0
    hints[:, :, 1, 0, 0] = 1.0
    hints[:, :, 2] = 0.5
    gt = torch.zeros(1, 1, 2, 2)
    gt[:, :, 0, 0] = 1.1

    metrics = hint_depth_reliability_metrics(hints, gt, patch_size=2)

    assert metrics["hint_count"].item() == 1
    assert torch.isfinite(metrics["hint_error_mean"])


def test_hint_reliability_rejects_misaligned_gate() -> None:
    hints = torch.ones(1, 1, 3, 2, 2)
    gt = torch.ones(1, 1, 2, 2)
    with pytest.raises(ValueError, match="patch count"):
        hint_depth_reliability_metrics(
            hints, gt, patch_size=1, local_gate=torch.ones(1, 3, 1)
        )


def test_local_gate_calibration_prefers_gate_matching_depth_reliability() -> None:
    hints = torch.zeros(1, 1, 3, 1, 2)
    hints[:, :, 0] = torch.tensor([[1.0, 1.0]])
    hints[:, :, 1] = 1.0
    gt = torch.tensor([[[[1.0, 2.0]]]])
    target = torch.tensor(
        [[[2.0], [2.0 * math.exp(-math.log(2.0) / 0.1)]]]
    )
    matching_gate = target.clone().requires_grad_(True)
    matching = local_gate_calibration_loss(
        hints, gt, matching_gate, patch_size=1, reliability_scale=0.1
    )
    reversed_gate = torch.flip(target, dims=(1,))
    reversed_loss = local_gate_calibration_loss(
        hints, gt, reversed_gate, patch_size=1, reliability_scale=0.1
    )
    assert matching is not None and reversed_loss is not None
    assert matching.item() < reversed_loss.item()
    matching.backward()
    assert matching_gate.grad is not None
    assert torch.isfinite(matching_gate.grad).all()


def test_local_gate_calibration_matches_patch_mean_error_ranking() -> None:
    hints = torch.zeros(1, 1, 3, 2, 4)
    # Patch 0 mixes exact hints with very bad hints. Patch 1 contains only
    # moderately inaccurate hints. Mean pixel reliability would rank patch 0
    # first, while mean log-depth error (the validation definition) ranks
    # patch 1 first.
    hints[:, :, 0] = torch.tensor(
        [
            [1.0, math.exp(1.0), math.exp(0.2), math.exp(0.2)],
            [1.0, math.exp(1.0), math.exp(0.2), math.exp(0.2)],
        ]
    )
    hints[:, :, 1] = 1.0
    gt = torch.ones(1, 1, 2, 4)
    target = torch.tensor(
        [[[2.0 * math.exp(-0.5 / 0.1)], [2.0 * math.exp(-0.2 / 0.1)]]]
    )
    old_patch0_target = 0.5 * (1.0 + math.exp(-1.0 / 0.1))
    old_patch1_target = math.exp(-0.2 / 0.1)
    assert old_patch0_target > old_patch1_target
    assert target[0, 0, 0] < target[0, 1, 0]

    aligned_gate = target.clone().requires_grad_(True)
    aligned = local_gate_calibration_loss(
        hints,
        gt,
        aligned_gate,
        patch_size=2,
        reliability_scale=0.1,
        target_aggregation="patch_mean_error",
    )
    reversed_loss = local_gate_calibration_loss(
        hints,
        gt,
        torch.flip(target, dims=(1,)),
        patch_size=2,
        reliability_scale=0.1,
        target_aggregation="patch_mean_error",
    )

    assert aligned is not None and reversed_loss is not None
    assert aligned.item() < reversed_loss.item()
    aligned.backward()
    assert aligned_gate.grad is not None
    assert torch.isfinite(aligned_gate.grad).all()


def test_local_gate_calibration_preserves_original_target_by_default() -> None:
    hints = torch.zeros(1, 1, 3, 2, 4)
    hints[:, :, 0] = torch.tensor(
        [
            [1.0, math.exp(1.0), math.exp(0.2), math.exp(0.2)],
            [1.0, math.exp(1.0), math.exp(0.2), math.exp(0.2)],
        ]
    )
    hints[:, :, 1] = 1.0
    gt = torch.ones(1, 1, 2, 4)
    original_target = torch.tensor(
        [
            [
                [2.0 * 0.5 * (1.0 + math.exp(-1.0 / 0.1))],
                [2.0 * math.exp(-0.2 / 0.1)],
            ]
        ]
    )

    matching = local_gate_calibration_loss(
        hints, gt, original_target, patch_size=2, reliability_scale=0.1
    )
    reversed_loss = local_gate_calibration_loss(
        hints,
        gt,
        torch.flip(original_target, dims=(1,)),
        patch_size=2,
        reliability_scale=0.1,
    )

    assert matching is not None and reversed_loss is not None
    assert matching.item() < reversed_loss.item()


def test_local_gate_calibration_returns_none_without_valid_hints() -> None:
    hints = torch.zeros(1, 1, 3, 2, 2)
    gt = torch.ones(1, 1, 2, 2)
    loss = local_gate_calibration_loss(
        hints, gt, torch.ones(1, 1, 1), patch_size=2
    )
    assert loss is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP regression test")
def test_local_gate_calibration_is_safe_under_cuda_autocast() -> None:
    hints = torch.zeros(1, 1, 3, 1, 2, device="cuda")
    hints[:, :, 0] = 1.0
    hints[:, :, 1] = 1.0
    gt = torch.tensor([[[[1.0, 2.0]]]], device="cuda")
    gate = torch.ones(1, 2, 1, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = local_gate_calibration_loss(hints, gt, gate, patch_size=1)
    assert loss is not None and loss.dtype == torch.float32
    loss.backward()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
