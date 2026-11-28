"""Two-stage frozen-scorer gate calibration for v99 point evidence."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v99 import (
    MTU3DCandidateLocalPointMemoryV99,
    MTU3DPTV3CandidateMemoryV99System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V100_ADAPTER_SCHEMA = (
    "nav3r-mtu3d-ptv3-frozen-v99-scorer-dual-gate-adapter/v100"
)

_GATE_SUFFIXES = (
    "object_logit_gate_raw",
    "frontier_logit_gate_raw",
)


class MTU3DCandidateLocalPointMemoryV100(MTU3DCandidateLocalPointMemoryV99):
    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "architecture": (
                    "frozen_selected_v99_candidate_scorer_with_zero_reset_"
                    "object_frontier_gate_calibration_v100"
                ),
                "point_scorer_frozen_during_v100": True,
                "source_scorer_selected_on_correct_cloud_selection_only": True,
                "source_scorer_controls_or_external_fold_used": False,
                "v100_trainable_parameters": list(_GATE_SUFFIXES),
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV100System(MTU3DPTV3CandidateMemoryV99System):
    def __init__(
        self,
        point_encoder: torch.nn.Module,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV100(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )


def load_frozen_v99_scorer(
    system: MTU3DPTV3CandidateMemoryV100System,
    source_state: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    named = dict(system.named_parameters())
    scorer_names = {
        name
        for name in named
        if name.startswith("point_memory_adapter.")
        and not name.endswith(_GATE_SUFFIXES)
    }
    source_scorer = {
        name: value
        for name, value in source_state.items()
        if name.startswith("point_memory_adapter.")
        and not name.endswith(_GATE_SUFFIXES)
    }
    if set(source_scorer) != scorer_names:
        missing = sorted(scorer_names.difference(source_scorer))
        extra = sorted(set(source_scorer).difference(scorer_names))
        raise RuntimeError(
            f"v100 source scorer names drifted; missing={missing}, extra={extra}"
        )
    with torch.no_grad():
        for name, value in source_scorer.items():
            if value.shape != named[name].shape:
                raise RuntimeError(f"v100 source scorer shape drifted for {name}")
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
        system.point_memory_adapter.object_logit_gate_raw.zero_()
        system.point_memory_adapter.frontier_logit_gate_raw.zero_()
    return {
        "source_scorer_parameter_count": int(
            sum(named[name].numel() for name in scorer_names)
        ),
        "source_scorer_parameter_names": sorted(scorer_names),
        "source_public_gates_discarded_and_reset_zero": True,
    }


def configure_frozen_v100_gate_training(
    system: MTU3DPTV3CandidateMemoryV100System,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad_(False)
    system.point_memory_adapter.object_logit_gate_raw.requires_grad_(True)
    system.point_memory_adapter.frontier_logit_gate_raw.requires_grad_(True)
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    expected = [
        "point_memory_adapter.object_logit_gate_raw",
        "point_memory_adapter.frontier_logit_gate_raw",
    ]
    if sorted(trainable) != sorted(expected):
        raise RuntimeError("v100 trainable boundary is not exactly two scalar gates")
    return {
        "policy": "frozen_zplusm_ptv3_mtu3d_and_selected_v99_scorer_two_gates_only",
        "trainable_parameter_count": 2,
        "frozen_parameter_count": int(
            sum(parameter.numel() for parameter in system.parameters()) - 2
        ),
        "trainable_names": trainable,
        "architecture_audit": system.point_memory_adapter.audit(),
    }
