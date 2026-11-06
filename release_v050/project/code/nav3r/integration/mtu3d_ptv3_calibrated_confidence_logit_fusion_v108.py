"""Expanded-range confidence fusion for a causally gated PTv3 ranker.

V105 bounded every residual head to magnitude one.  Its development gates
consistently saturated at that boundary, so v108 predeclares a four-logit
maximum while keeping exactly the same label-free reliability features and
the same 18-parameter trainable boundary.  A zero PTv3 score remains an exact
frozen MTU3D identity for every gate value.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn as nn

from .mtu3d_ptv3_confidence_logit_fusion_v105 import (
    FrozenV102ConfidenceLogitFusionV105,
    MTU3DPTV3ConfidenceLogitFusionV105System,
    _ConfidenceHead,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


V108_ADAPTER_SCHEMA = (
    "nav3r-frozen-v102-mtu3d-calibrated-confidence-logit-fusion/v108"
)
V108_MAX_ABS_LOGIT_SCALE = 4.0


class _ExpandedConfidenceHead(_ConfidenceHead):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return V108_MAX_ABS_LOGIT_SCALE * super().forward(features)


class FrozenV102CalibratedConfidenceLogitFusionV108(
    FrozenV102ConfidenceLogitFusionV105
):
    def __init__(
        self,
        ranker: CandidateLocalPTV3TypeRankerV66,
        *,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__(
            ranker,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        self.object_ground_gate = _ExpandedConfidenceHead()
        self.frontier_ground_gate = _ExpandedConfidenceHead()
        self.decision_gate = _ExpandedConfidenceHead()

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": V108_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_ranker_and_mtu3d_state_adaptive_calibrated_"
                    "confidence_logit_residual"
                ),
                "maximum_absolute_logit_residual_scale": (
                    V108_MAX_ABS_LOGIT_SCALE
                ),
                "expanded_scale_predeclared_from_v105_boundary_saturation": True,
            }
        )
        return report

    def public_parameters(self) -> Dict[str, Any]:
        values = super().public_parameters()
        return {
            name: {**head, "scale": V108_MAX_ABS_LOGIT_SCALE * head["scale"]}
            for name, head in values.items()
        }


class MTU3DPTV3CalibratedConfidenceLogitFusionV108System(
    MTU3DPTV3ConfidenceLogitFusionV105System
):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        ranker: CandidateLocalPTV3TypeRankerV66,
        ranker_checkpoint_sha256: str,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = (
            FrozenV102CalibratedConfidenceLogitFusionV108(
                ranker,
                layer_index=layer_index,
                ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            )
        )


def configure_frozen_v108_training(
    system: MTU3DPTV3CalibratedConfidenceLogitFusionV108System,
    *,
    ground_only: bool = False,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for name, parameter in fusion.named_parameters():
        parameter.requires_grad = not name.startswith("ranker.") and not (
            ground_only and name.startswith("decision_gate.")
        )
    observed_count = sum(
        parameter.numel() for parameter in system.parameters() if parameter.requires_grad
    )
    expected_count = 12 if ground_only else 18
    if observed_count != expected_count:
        raise RuntimeError(f"v108 trainable boundary drifted: {observed_count}")
    return {
        "policy": (
            "frozen_sonata_mtu3d_v102_ranker_calibrated_confidence_"
            + ("ground_gates_only" if ground_only else "gates_only")
        ),
        "ground_only": bool(ground_only),
        "trainable_parameter_count": observed_count,
        "trainable_names": [
            name
            for name, parameter in system.named_parameters()
            if parameter.requires_grad
        ],
        "architecture_audit": fusion.audit(),
    }
