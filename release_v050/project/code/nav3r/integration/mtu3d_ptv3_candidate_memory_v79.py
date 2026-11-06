"""Object-semantic multiplicative gate over PTv3 candidate content.

V78 showed that a separate semantic rank direction conflicts with the frozen
MTU3D task geometry.  V79 instead uses the aligned, goal-conditioned semantic
compatibility only to scale the candidate's existing low-rank PTv3 content.
The semantic term is therefore identically zero when PTv3 content is zero and
cannot manufacture a candidate update on its own.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DCandidateLocalPointMemoryV77,
    MTU3DPTV3CandidateMemoryV77System,
    ObjectAwareAlignedSemanticShellPTV3Attention,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V79_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-semantic-content-gate-adapter/v79"


class SemanticGatedPTV3ContentAttention(
    ObjectAwareAlignedSemanticShellPTV3Attention
):
    def _semantic_content_gate(
        self,
        *,
        semantic_aux: torch.Tensor,
        point_memory: Mapping[str, Any],
        query_valid: torch.Tensor,
        has_points: torch.Tensor,
    ) -> torch.Tensor:
        query_is_object = point_memory["query_is_object"].bool()
        evidence = query_valid & has_points
        object_evidence = evidence & query_is_object
        centered = self._center_valid(semantic_aux, evidence)
        return torch.tanh(centered) * object_evidence.to(semantic_aux.dtype)

    def _compose_delta(
        self,
        *,
        content: torch.Tensor,
        context: torch.Tensor,
        point_aux: torch.Tensor,
        semantic_aux: torch.Tensor,
        point_memory: Mapping[str, Any],
        query_valid: torch.Tensor,
        has_points: torch.Tensor,
    ) -> torch.Tensor:
        del context
        semantic_gate = self._semantic_content_gate(
            semantic_aux=semantic_aux,
            point_memory=point_memory,
            query_valid=query_valid,
            has_points=has_points,
        )
        gated_content = content * (1.0 + semantic_gate.unsqueeze(-1))
        point_rank = torch.tanh(self._center_valid(point_aux, query_valid))
        delta = gated_content + point_rank.unsqueeze(-1) * self.rank_value_direction
        return delta * has_points.unsqueeze(-1).to(delta.dtype)


class MTU3DCandidateLocalPointMemoryV79(MTU3DCandidateLocalPointMemoryV77):
    def __init__(
        self,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        source = navigation_model.unified_encoder.unified_encoder[
            layer_index
        ].memory2ca["mv"]
        self.fusion = SemanticGatedPTV3ContentAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source.multihead_attn.embed_dim),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "architecture": (
                    "object_semantic_multiplicative_gate_over_ptv3_content_"
                    "after_layer3_before_layer4_v79"
                ),
                "semantic_compatibility_scales_existing_ptv3_content": True,
                "semantic_path_can_create_update_without_ptv3": False,
                "separate_semantic_rank_direction_used": False,
                "semantic_auxiliary_added_directly_to_deployed_logits": False,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV79System(MTU3DPTV3CandidateMemoryV77System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV79(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

