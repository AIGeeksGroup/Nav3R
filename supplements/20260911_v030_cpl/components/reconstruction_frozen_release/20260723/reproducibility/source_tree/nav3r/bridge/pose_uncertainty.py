from __future__ import annotations

import math
from typing import Tuple

import torch


def uncertainty_aware_hint_gate(
    base_gate: float,
    *,
    translation_std: float,
    rotation_std_deg: float,
    translation_reference: float = 0.02,
    rotation_reference_deg: float = 1.0,
    attenuation_strength: float = 0.25,
    min_scale: float = 0.2,
) -> Tuple[float, float]:
    """Attenuate geometric hints when upstream pose covariance is high.

    The policy leaves clean-pose inference unchanged and smoothly approaches a
    Stream3R-only fallback as uncertainty grows. Standard deviations should come
    from SLAM/odometry covariance; the eval CLI can inject known synthetic noise.
    """
    if translation_std < 0 or rotation_std_deg < 0:
        raise ValueError("Pose uncertainty must be non-negative")
    if translation_reference <= 0 or rotation_reference_deg <= 0:
        raise ValueError("Pose uncertainty references must be positive")
    if attenuation_strength < 0:
        raise ValueError("attenuation_strength must be non-negative")
    if not 0.0 <= min_scale <= 1.0:
        raise ValueError("min_scale must be in [0,1]")

    normalized_energy = (
        (translation_std / translation_reference) ** 2
        + (rotation_std_deg / rotation_reference_deg) ** 2
    )
    scale = max(min_scale, math.exp(-attenuation_strength * normalized_energy))
    return float(base_gate) * scale, scale


def cumulative_pose_uncertainty(
    incremental_residuals: torch.Tensor,
) -> torch.Tensor:
    """Convert sampled odometry residuals to accumulated uncertainty.

    ``incremental_residuals`` has shape ``[B, S-1, 6]`` with translation in
    metres and axis-angle rotation in degrees. Independent odometry covariance
    accumulates additively, so standard deviation accumulates as the
    root-sum-square. The returned reference frame is exactly zero.
    """
    if incremental_residuals.ndim != 3 or incremental_residuals.shape[-1] != 6:
        raise ValueError(
            "incremental_residuals must have shape [B,S-1,6], got "
            f"{tuple(incremental_residuals.shape)}"
        )
    if not torch.isfinite(incremental_residuals).all():
        raise ValueError("incremental_residuals must be finite")

    translation_variance = incremental_residuals[..., :3].square().sum(dim=-1)
    rotation_variance = incremental_residuals[..., 3:].square().sum(dim=-1)
    accumulated = torch.stack(
        [
            torch.sqrt(torch.cumsum(translation_variance, dim=1)),
            torch.sqrt(torch.cumsum(rotation_variance, dim=1)),
        ],
        dim=-1,
    )
    reference = torch.zeros(
        incremental_residuals.shape[0],
        1,
        2,
        device=incremental_residuals.device,
        dtype=incremental_residuals.dtype,
    )
    return torch.cat([reference, accumulated], dim=1)


def pose_uncertainty_reliability(
    pose_uncertainty: torch.Tensor,
    *,
    translation_reference: float,
    rotation_reference_deg: float,
    min_scale: float = 0.2,
) -> torch.Tensor:
    """Map calibrated pose standard deviations to a hint reliability.

    The two reference values are half-life points: when both uncertainty
    channels equal their references, reliability is 0.5. Zero uncertainty is
    an exact identity (reliability 1), which preserves clean-pose inference.
    """
    if pose_uncertainty.ndim != 3 or pose_uncertainty.shape[-1] != 2:
        raise ValueError(
            "pose_uncertainty must have shape [B,S,2], got "
            f"{tuple(pose_uncertainty.shape)}"
        )
    if not torch.isfinite(pose_uncertainty).all():
        raise ValueError("pose_uncertainty must be finite")
    if (pose_uncertainty < 0).any():
        raise ValueError("pose_uncertainty must be non-negative")
    if translation_reference <= 0 or rotation_reference_deg <= 0:
        raise ValueError("Pose uncertainty references must be positive")
    if not 0.0 <= min_scale <= 1.0:
        raise ValueError("min_scale must be in [0,1]")

    normalized_energy = 0.5 * (
        (pose_uncertainty[..., 0] / float(translation_reference)).square()
        + (pose_uncertainty[..., 1] / float(rotation_reference_deg)).square()
    )
    reliability = torch.pow(
        torch.tensor(
            2.0,
            device=pose_uncertainty.device,
            dtype=pose_uncertainty.dtype,
        ),
        -normalized_energy,
    )
    return reliability.clamp_min(float(min_scale))


def fuse_pose_reliability_into_confidence(
    base_confidence: torch.Tensor,
    pose_uncertainty: torch.Tensor,
    *,
    translation_reference: float,
    rotation_reference_deg: float,
    min_scale: float = 0.2,
    epsilon: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply one per-frame pose reliability to every patch in that frame."""
    if base_confidence.ndim != 3 or base_confidence.shape[-1] != 1:
        raise ValueError(
            "base_confidence must have shape [B*S,P,1], got "
            f"{tuple(base_confidence.shape)}"
        )
    reliability = pose_uncertainty_reliability(
        pose_uncertainty,
        translation_reference=translation_reference,
        rotation_reference_deg=rotation_reference_deg,
        min_scale=min_scale,
    )
    if base_confidence.shape[0] != reliability.shape[0] * reliability.shape[1]:
        raise ValueError(
            "base_confidence leading dimension must equal B*S from "
            "pose_uncertainty"
        )
    reliability = reliability.reshape(base_confidence.shape[0], 1, 1)
    effective = (base_confidence * reliability).clamp(
        float(epsilon), 1.0 - float(epsilon)
    )
    return effective, reliability


def calibrate_mass_preserving_pose_reliability(
    base_confidence: torch.Tensor,
    residual_logit: torch.Tensor,
    present: torch.Tensor,
    pose_uncertainty: torch.Tensor,
    *,
    translation_reference: float,
    rotation_reference_deg: float,
    min_scale: float = 0.2,
    epsilon: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Redistribute local trust while preserving total gate mass per sequence.

    Pose reliability enters as a log-odds bias. A single scalar offset is then
    solved independently for each sequence so that the sum of calibrated
    confidence over valid patches exactly matches the no-uncertainty baseline.
    This separates *where* hints are trusted from *how much* hint fusion the
    sequence receives globally.
    """
    if base_confidence.ndim != 3 or base_confidence.shape[-1] != 1:
        raise ValueError(
            "base_confidence must have shape [B*S,P,1], got "
            f"{tuple(base_confidence.shape)}"
        )
    if residual_logit.shape != base_confidence.shape:
        raise ValueError("residual_logit must match base_confidence")
    if present.shape != base_confidence.shape:
        raise ValueError("present must match base_confidence")
    reliability = pose_uncertainty_reliability(
        pose_uncertainty,
        translation_reference=translation_reference,
        rotation_reference_deg=rotation_reference_deg,
        min_scale=min_scale,
    )
    batch_size, sequence_length = reliability.shape
    if base_confidence.shape[0] != batch_size * sequence_length:
        raise ValueError(
            "base_confidence leading dimension must equal B*S from "
            "pose_uncertainty"
        )
    if not torch.isfinite(residual_logit).all():
        raise ValueError("residual_logit must be finite")
    if not torch.isfinite(present).all():
        raise ValueError("present must be finite")
    if (present < 0).any() or (present > 1).any():
        raise ValueError("present must lie in [0,1]")

    base = base_confidence.clamp(float(epsilon), 1.0 - float(epsilon))
    baseline_logits = torch.logit(base) + residual_logit
    baseline_calibrated = torch.sigmoid(baseline_logits)
    reliability_flat = reliability.reshape(
        batch_size * sequence_length, 1, 1
    )
    if torch.equal(reliability, torch.ones_like(reliability)):
        return (
            baseline_calibrated,
            reliability_flat,
            baseline_calibrated.new_zeros(()),
        )

    patch_count = base_confidence.shape[1]
    logits_by_sequence = baseline_logits.reshape(
        batch_size, sequence_length, patch_count, 1
    )
    present_by_sequence = present.reshape(
        batch_size, sequence_length, patch_count, 1
    )
    biased_logits = logits_by_sequence + reliability.clamp_min(
        float(epsilon)
    ).log().reshape(batch_size, sequence_length, 1, 1)
    target_mass = (
        baseline_calibrated.reshape(
            batch_size, sequence_length, patch_count, 1
        )
        * present_by_sequence
    ).sum(dim=(1, 2, 3))
    valid_mass = present_by_sequence.sum(dim=(1, 2, 3))

    # A monotonic bisection solves the one-dimensional equality constraint.
    # The numerical bounds/iterations are fixed implementation precision, not
    # experiment hyperparameters.
    with torch.no_grad():
        low = torch.full_like(target_mass, -20.0)
        high = torch.full_like(target_mass, 20.0)
        detached_logits = biased_logits.detach()
        detached_present = present_by_sequence.detach()
        detached_target = target_mass.detach()
        for _ in range(32):
            midpoint = (low + high) * 0.5
            mass = (
                torch.sigmoid(
                    detached_logits
                    + midpoint.reshape(batch_size, 1, 1, 1)
                )
                * detached_present
            ).sum(dim=(1, 2, 3))
            below_target = mass < detached_target
            low = torch.where(below_target, midpoint, low)
            high = torch.where(below_target, high, midpoint)
        offset = (low + high) * 0.5
        offset = torch.where(valid_mass > 0, offset, torch.zeros_like(offset))

    calibrated = torch.sigmoid(
        biased_logits + offset.reshape(batch_size, 1, 1, 1)
    )
    calibrated_mass = (calibrated * present_by_sequence).sum(
        dim=(1, 2, 3)
    )
    relative_error = (
        (calibrated_mass - target_mass).abs()
        / target_mass.abs().clamp_min(1e-6)
    )
    return (
        calibrated.reshape_as(base_confidence),
        reliability_flat,
        relative_error.max(),
    )
