from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


@torch.no_grad()
def confidence_error_summary(
    confidence: torch.Tensor,
    absolute_log_error: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Measure whether larger confidence actually means smaller depth error."""

    if confidence.shape != absolute_log_error.shape or confidence.shape != valid.shape:
        raise ValueError("confidence, absolute_log_error and valid must share a shape")

    finite = torch.isfinite(confidence) & torch.isfinite(absolute_log_error)
    keep = valid.bool() & finite
    zero = absolute_log_error.detach().sum() * 0.0
    if not keep.any():
        return {
            "count": zero,
            "error_mean": zero,
            "low_confidence_error": zero,
            "high_confidence_error": zero,
            "high_minus_low_error": zero,
            "confidence_error_correlation": zero,
        }

    scores = confidence.detach().float()[keep]
    errors = absolute_log_error.detach().float()[keep]
    order = torch.argsort(scores)
    quartile_size = max(1, int(order.numel()) // 4)
    low_error = errors[order[:quartile_size]].mean()
    high_error = errors[order[-quartile_size:]].mean()

    centered_scores = scores - scores.mean()
    centered_errors = errors - errors.mean()
    denominator = torch.sqrt(
        centered_scores.square().sum() * centered_errors.square().sum()
    )
    correlation = (
        (centered_scores * centered_errors).sum() / denominator.clamp_min(1e-8)
        if denominator > 1e-8
        else zero
    )
    return {
        "count": torch.tensor(float(scores.numel()), device=errors.device),
        "error_mean": errors.mean(),
        "low_confidence_error": low_error,
        "high_confidence_error": high_error,
        "high_minus_low_error": high_error - low_error,
        "confidence_error_correlation": correlation,
    }


@torch.no_grad()
def hint_depth_reliability_metrics(
    depth_hints: torch.Tensor,
    ground_truth_depth: torch.Tensor,
    *,
    patch_size: int,
    local_gate: Optional[torch.Tensor] = None,
    epsilon: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Audit MVSplat confidence and the learned local gate against GT depth.

    The error is ``abs(log(hint / ground_truth))``.  It is scale-relative, so
    the same percentage error receives the same score at near and far depths.
    Negative confidence/error correlation and a negative high-minus-low gap
    indicate useful confidence ranking.
    """

    if depth_hints.ndim != 5 or depth_hints.shape[2] < 1:
        raise ValueError("depth_hints must be [B, S, C, H, W]")
    if ground_truth_depth.ndim == 5 and ground_truth_depth.shape[2] == 1:
        ground_truth_depth = ground_truth_depth[:, :, 0]
    if ground_truth_depth.ndim != 4:
        raise ValueError("ground_truth_depth must be [B, S, H, W]")
    if depth_hints.shape[:2] != ground_truth_depth.shape[:2] or depth_hints.shape[-2:] != ground_truth_depth.shape[-2:]:
        raise ValueError("depth hints and ground-truth depth must align")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    hint_depth = depth_hints[:, :, 0].float()
    if depth_hints.shape[2] >= 2:
        present = depth_hints[:, :, 1].float() > 0
    else:
        present = hint_depth > 0
    confidence = (
        depth_hints[:, :, 2].float().clamp(0.0, 1.0)
        if depth_hints.shape[2] >= 3
        else present.float()
    )
    gt_depth = ground_truth_depth.float()
    valid = (
        present
        & (hint_depth > epsilon)
        & (gt_depth > epsilon)
        & torch.isfinite(hint_depth)
        & torch.isfinite(gt_depth)
    )
    absolute_log_error = torch.abs(
        torch.log(hint_depth.clamp_min(epsilon))
        - torch.log(gt_depth.clamp_min(epsilon))
    )

    pixel_summary = confidence_error_summary(confidence, absolute_log_error, valid)
    metrics = {f"hint_{key}": value for key, value in pixel_summary.items()}

    if local_gate is None:
        return metrics

    batch_sequence = hint_depth.shape[0] * hint_depth.shape[1]
    valid_2d = valid.reshape(batch_sequence, 1, *valid.shape[-2:]).float()
    error_2d = absolute_log_error.reshape(
        batch_sequence, 1, *absolute_log_error.shape[-2:]
    )
    patch_valid_fraction = F.avg_pool2d(
        valid_2d, kernel_size=patch_size, stride=patch_size
    )
    patch_error = F.avg_pool2d(
        error_2d * valid_2d, kernel_size=patch_size, stride=patch_size
    ) / patch_valid_fraction.clamp_min(epsilon)
    patch_valid = patch_valid_fraction > 0

    flattened_gate = local_gate.detach().float().reshape(batch_sequence, -1)
    flattened_error = patch_error.flatten(1)
    flattened_valid = patch_valid.flatten(1)
    if flattened_gate.shape != flattened_error.shape:
        raise ValueError(
            "local_gate patch count does not match pooled depth hints: "
            f"{tuple(flattened_gate.shape)} vs {tuple(flattened_error.shape)}"
        )
    gate_summary = confidence_error_summary(
        flattened_gate, flattened_error, flattened_valid
    )
    metrics.update({f"local_gate_{key}": value for key, value in gate_summary.items()})
    return metrics


def local_gate_calibration_loss(
    depth_hints: torch.Tensor,
    ground_truth_depth: torch.Tensor,
    local_gate: torch.Tensor,
    *,
    patch_size: int,
    reliability_scale: float = 0.1,
    target_aggregation: str = "mean_pixel_reliability",
    epsilon: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Supervise a patchwise hint gate with actual sparse-depth reliability.

    ``mean_pixel_reliability`` preserves the original target definition by
    averaging ``exp(-error / scale)`` over each patch.  ``patch_mean_error``
    instead computes ``exp(-mean(error) / scale)`` and therefore matches the
    patch-level validation ranking.  The latter avoids incorrectly rewarding a
    patch that mixes a few exact hints with several very poor ones.

    The local gate lies in [0, 2], so half of it is trained as a soft
    probability. Only patches containing valid sparse hints and valid
    ground-truth depth contribute to the loss.
    """

    if reliability_scale <= 0:
        raise ValueError("reliability_scale must be positive")
    if target_aggregation not in {"mean_pixel_reliability", "patch_mean_error"}:
        raise ValueError(
            "target_aggregation must be 'mean_pixel_reliability' or "
            "'patch_mean_error'"
        )
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if depth_hints.ndim != 5 or depth_hints.shape[2] < 1:
        raise ValueError("depth_hints must be [B, S, C, H, W]")
    if ground_truth_depth.ndim == 5 and ground_truth_depth.shape[2] == 1:
        ground_truth_depth = ground_truth_depth[:, :, 0]
    if ground_truth_depth.ndim != 4:
        raise ValueError("ground_truth_depth must be [B, S, H, W]")
    if depth_hints.shape[:2] != ground_truth_depth.shape[:2] or depth_hints.shape[-2:] != ground_truth_depth.shape[-2:]:
        raise ValueError("depth hints and ground-truth depth must align")

    hint_depth = depth_hints[:, :, 0].float()
    present = (
        depth_hints[:, :, 1].float() > 0
        if depth_hints.shape[2] >= 2
        else hint_depth > 0
    )
    gt_depth = ground_truth_depth.float()
    valid = (
        present
        & (hint_depth > epsilon)
        & (gt_depth > epsilon)
        & torch.isfinite(hint_depth)
        & torch.isfinite(gt_depth)
    )
    absolute_log_error = torch.abs(
        torch.log(hint_depth.clamp_min(epsilon))
        - torch.log(gt_depth.clamp_min(epsilon))
    )
    batch_sequence = hint_depth.shape[0] * hint_depth.shape[1]
    valid_2d = valid.reshape(batch_sequence, 1, *valid.shape[-2:]).float()
    patch_valid_fraction = F.avg_pool2d(
        valid_2d, kernel_size=patch_size, stride=patch_size
    )
    if target_aggregation == "mean_pixel_reliability":
        pixel_reliability_2d = torch.exp(
            -absolute_log_error / float(reliability_scale)
        ).reshape(batch_sequence, 1, *absolute_log_error.shape[-2:])
        patch_target = F.avg_pool2d(
            pixel_reliability_2d * valid_2d,
            kernel_size=patch_size,
            stride=patch_size,
        ) / patch_valid_fraction.clamp_min(epsilon)
    else:
        absolute_log_error_2d = absolute_log_error.reshape(
            batch_sequence, 1, *absolute_log_error.shape[-2:]
        )
        patch_error = F.avg_pool2d(
            absolute_log_error_2d * valid_2d,
            kernel_size=patch_size,
            stride=patch_size,
        ) / patch_valid_fraction.clamp_min(epsilon)
        patch_target = torch.exp(-patch_error / float(reliability_scale))
    patch_valid = patch_valid_fraction.flatten(1) > 0

    predicted = local_gate.float().reshape(batch_sequence, -1) * 0.5
    target = patch_target.flatten(1)
    if predicted.shape != target.shape:
        raise ValueError(
            "local_gate patch count does not match pooled depth hints: "
            f"{tuple(predicted.shape)} vs {tuple(target.shape)}"
        )
    if not patch_valid.any():
        return None
    # CUDA AMP deliberately rejects probability-space BCE even when its
    # operands have already been cast to float32.  The calibration loss is
    # small, so evaluate this final reduction outside autocast while retaining
    # the differentiable path to the local gate.
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        return F.binary_cross_entropy(
            predicted[patch_valid].float().clamp(epsilon, 1.0 - epsilon),
            target[patch_valid].detach().float(),
        )
