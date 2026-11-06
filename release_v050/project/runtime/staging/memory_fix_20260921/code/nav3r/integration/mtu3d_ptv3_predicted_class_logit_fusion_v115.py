"""MTU3D-order-aligned PTv3 reranking for frozen object/frontier decisions.

MTU3D deploys a hierarchical choice: first select object versus frontier,
then select a candidate only inside that chosen class.  Earlier ground-only
fusion versions trained and perturbed both classes at once.  V115 preserves
the frozen MTU3D decision exactly and applies the PTv3 residual only inside
its predicted class.  The class mask is label-free at inference and makes
the trainable grounding path match the action-producing path.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn

from .mtu3d_ptv3_calibrated_confidence_logit_fusion_v108 import (
    FrozenV102CalibratedConfidenceLogitFusionV108,
    MTU3DPTV3CalibratedConfidenceLogitFusionV108System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


V115_ADAPTER_SCHEMA = (
    "nav3r-frozen-v102-mtu3d-predicted-class-calibrated-confidence-"
    "logit-fusion/v115"
)


class FrozenV102PredictedClassLogitFusionV115(
    FrozenV102CalibratedConfidenceLogitFusionV108
):
    """Apply candidate residuals only to the frozen MTU3D selected class."""

    def residuals(
        self,
        point_memory: Mapping[str, Any],
        category_index: torch.Tensor,
        *,
        real_object_mask: torch.Tensor,
        baseline_ground_logits: torch.Tensor,
        baseline_decision_logits: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        output = super().residuals(
            point_memory,
            category_index,
            real_object_mask=real_object_mask,
            baseline_ground_logits=baseline_ground_logits,
            baseline_decision_logits=baseline_decision_logits,
            gate_mode=gate_mode,
        )
        frozen_type = baseline_decision_logits.float().argmax(dim=-1)
        selected_class_mask = torch.where(
            frozen_type[:, None] == 1,
            real_object_mask.bool(),
            ~real_object_mask.bool(),
        )
        selected_class_mask &= dict(point_memory)["query_valid"].bool()
        output["ground_delta"] = output["ground_delta"] * selected_class_mask.to(
            output["ground_delta"].dtype
        )
        output["decision_delta"] = torch.zeros_like(output["decision_delta"])
        output["frozen_mtu3d_predicted_type"] = frozen_type
        output["selected_class_ground_mask"] = selected_class_mask
        return output

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": V115_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_ranker_and_mtu3d_predicted_class_only_"
                    "calibrated_confidence_ground_residual"
                ),
                "official_mtu3d_selection_order_aligned": True,
                "selected_class_source": "frozen_mtu3d_decision_argmax",
                "nonselected_class_ground_residual_exact_zero": True,
                "decision_logits_modified": False,
                "teacher_label_or_goal_coordinate_needed_at_inference": False,
            }
        )
        return report


class MTU3DPTV3PredictedClassLogitFusionV115System(
    MTU3DPTV3CalibratedConfidenceLogitFusionV108System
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
        self.point_memory_adapter = FrozenV102PredictedClassLogitFusionV115(
            ranker,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )


def configure_frozen_v115_training(
    system: MTU3DPTV3PredictedClassLogitFusionV115System,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for name, parameter in fusion.named_parameters():
        parameter.requires_grad = not name.startswith("ranker.") and not name.startswith(
            "decision_gate."
        )
    observed_count = sum(
        parameter.numel() for parameter in system.parameters() if parameter.requires_grad
    )
    if observed_count != 12:
        raise RuntimeError(f"v115 trainable boundary drifted: {observed_count}")
    return {
        "policy": "frozen_sonata_mtu3d_predicted_class_ground_gates_only",
        "ground_only": True,
        "trainable_parameter_count": observed_count,
        "trainable_names": [
            name for name, parameter in system.named_parameters() if parameter.requires_grad
        ],
        "architecture_audit": fusion.audit(),
    }
