"""Joint-aligned training protocol for the v99 candidate-local scorer."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v99 import (
    MTU3DCandidateLocalPointMemoryV99,
    MTU3DPTV3CandidateMemoryV99System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V101_ADAPTER_SCHEMA = (
    "nav3r-mtu3d-ptv3-joint-aligned-direct-ground-scorer-adapter/v101"
)


class MTU3DCandidateLocalPointMemoryV101(MTU3DCandidateLocalPointMemoryV99):
    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "architecture": (
                    "v99_direct_candidate_local_ptv3_scorer_with_joint_"
                    "aligned_train_row_protocol_v101"
                ),
                "model_math_identical_to_v99": True,
                "ground_scorer_train_rows_require_frozen_decision_correct": True,
                "selection_and_external_rows_filtered": False,
                "frozen_decision_logits_modified": False,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV101System(MTU3DPTV3CandidateMemoryV99System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV101(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
