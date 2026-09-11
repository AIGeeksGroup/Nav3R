"""Frozen six-channel confidence interventions for ICRA v011 E4.

Only the confidence tensor is changed. Depth hints, validity masks, geometry,
weights, and all downstream model settings remain outside this helper.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


E4_INTERVENTIONS = {"none", "valid_one", "global_constant", "valid_shuffle"}


def intervene_confidence_channel(
    depth_confidence: torch.Tensor,
    depth_masks_bool: torch.Tensor,
    *,
    intervention: str,
    global_constant: float = 0.5,
    shuffle_seed: int = 20260831,
) -> Tuple[torch.Tensor, Dict[str, float | int | str]]:
    """Return an intervened confidence tensor and a compact causal audit."""

    if intervention not in E4_INTERVENTIONS:
        raise ValueError(
            f"unsupported E4 confidence intervention {intervention!r}; "
            f"expected one of {sorted(E4_INTERVENTIONS)}"
        )
    if depth_confidence.shape != depth_masks_bool.shape:
        raise ValueError("confidence and validity-mask shapes must match exactly")
    if not 0.0 <= float(global_constant) <= 1.0:
        raise ValueError("global_constant must lie in [0, 1]")

    mask = depth_masks_bool.bool()
    original = depth_confidence.float()
    output = original.clone()
    valid_before = original[mask].clone()

    if intervention == "valid_one":
        output.zero_()
        output[mask] = 1.0
    elif intervention == "global_constant":
        output.zero_()
        output[mask] = float(global_constant)
    elif intervention == "valid_shuffle" and valid_before.numel() > 1:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(shuffle_seed))
        permutation = torch.randperm(valid_before.numel(), generator=generator)
        output.zero_()
        output[mask] = valid_before[permutation.to(valid_before.device)]

    valid_after = output[mask]
    invalid_after = output[~mask]
    changed = (valid_after != valid_before) if valid_before.numel() else valid_before.bool()
    multiset_preserved = True
    if intervention == "valid_shuffle" and valid_before.numel():
        multiset_preserved = bool(
            torch.equal(
                torch.sort(valid_before.detach().cpu()).values,
                torch.sort(valid_after.detach().cpu()).values,
            )
        )

    audit: Dict[str, float | int | str] = {
        "intervention": intervention,
        "global_constant": float(global_constant),
        "shuffle_seed": int(shuffle_seed),
        "valid_count": int(valid_before.numel()),
        "valid_mean_before": float(valid_before.mean().item()) if valid_before.numel() else 0.0,
        "valid_mean_after": float(valid_after.mean().item()) if valid_after.numel() else 0.0,
        "valid_changed_fraction": float(changed.float().mean().item()) if changed.numel() else 0.0,
        "invalid_max_abs_after": float(invalid_after.abs().max().item()) if invalid_after.numel() else 0.0,
        "shuffle_multiset_preserved": int(multiset_preserved),
    }
    return output, audit
