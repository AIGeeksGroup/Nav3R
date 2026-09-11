from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Optional

import torch
from torch import nn


ANCHOR_LOSS_MODES = {"absolute", "relative_rms"}


def parameter_anchor_loss(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
    anchors: Mapping[str, torch.Tensor],
    *,
    mode: str = "absolute",
    scale_floor: float = 1e-3,
) -> Optional[torch.Tensor]:
    """Measure drift from pretrained parameters with an auditable scale.

    ``absolute`` preserves the legacy mean-squared parameter penalty.
    ``relative_rms`` divides each tensor's mean-squared drift by the
    pretrained tensor's mean-square magnitude.  The latter prevents large
    and small heads from receiving incomparable protection merely because
    their parameter scales differ.
    """

    if mode not in ANCHOR_LOSS_MODES:
        raise ValueError(f"Unsupported parameter anchor mode: {mode}")
    if scale_floor <= 0:
        raise ValueError("scale_floor must be positive")

    terms: list[torch.Tensor] = []
    for name, parameter in named_parameters:
        if not parameter.requires_grad or name not in anchors:
            continue
        reference = anchors[name].to(device=parameter.device, dtype=torch.float32)
        delta = parameter.float() - reference
        term = delta.square().mean()
        if mode == "relative_rms":
            reference_mean_square = reference.square().mean().clamp_min(
                float(scale_floor) ** 2
            )
            term = term / reference_mean_square
        terms.append(term)

    if not terms:
        return None
    return torch.stack(terms).mean()


def scaled_submodule_parameter_groups(
    root: nn.Module,
    scaled_submodule: nn.Module,
    *,
    base_lr: float,
    lr_multiplier: float,
) -> list[dict[str, object]]:
    """Split trainable parameters without overlap for differential learning rates."""

    if base_lr <= 0:
        raise ValueError("base_lr must be positive")
    if lr_multiplier <= 0:
        raise ValueError("lr_multiplier must be positive")

    scaled_ids = {
        id(parameter)
        for parameter in scaled_submodule.parameters()
        if parameter.requires_grad
    }
    base_parameters: list[nn.Parameter] = []
    scaled_parameters: list[nn.Parameter] = []
    for parameter in root.parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in scaled_ids:
            scaled_parameters.append(parameter)
        else:
            base_parameters.append(parameter)

    groups: list[dict[str, object]] = []
    if base_parameters:
        groups.append({"params": base_parameters, "lr": float(base_lr)})
    if scaled_parameters:
        groups.append(
            {
                "params": scaled_parameters,
                "lr": float(base_lr) * float(lr_multiplier),
            }
        )
    if not groups:
        raise ValueError("No trainable parameters were found")
    return groups


def resolve_warmup_steps(total_steps: int, warmup_fraction: float) -> int:
    """Resolve a true step-based warmup while leaving room for LR decay."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if total_steps == 1 or warmup_fraction == 0.0:
        return 0
    requested = max(1, int(round(float(total_steps) * float(warmup_fraction))))
    return min(requested, total_steps - 1)


def warmup_cosine_multiplier(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    warmup_start_factor: float,
    eta_min_factor: float,
) -> float:
    """Return one multiplier shared by all optimizer parameter groups."""

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0, total_steps)")
    if not 0.0 <= warmup_start_factor <= 1.0:
        raise ValueError("warmup_start_factor must be in [0, 1]")
    if not 0.0 <= eta_min_factor <= 1.0:
        raise ValueError("eta_min_factor must be in [0, 1]")

    bounded_step = min(max(int(step), 0), total_steps)
    if warmup_steps > 0 and bounded_step < warmup_steps:
        progress = float(bounded_step) / float(warmup_steps)
        return warmup_start_factor + (1.0 - warmup_start_factor) * progress

    decay_steps = total_steps - warmup_steps
    progress = float(bounded_step - warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return eta_min_factor + (1.0 - eta_min_factor) * cosine
