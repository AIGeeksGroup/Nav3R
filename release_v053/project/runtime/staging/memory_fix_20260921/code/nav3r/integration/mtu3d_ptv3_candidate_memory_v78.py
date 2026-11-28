"""PTv3-dependent semantic ranking residual for frozen MTU3D.

V77 proved that aligned same-source semantics identify object targets, while
the deployed attention used them only to choose points *within* a candidate.
V78 also lets that compatibility modulate the candidate hidden residual.  The
modulation is multiplied by the norm of the candidate's PTv3 context, so
semantic features can never create a deployed update without non-zero frozen
PTv3 evidence.  It remains a single insertion after layer 3.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DCandidateLocalPointMemoryV77,
    MTU3DPTV3CandidateMemoryV77System,
    ObjectAwareAlignedSemanticShellPTV3Attention,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V78_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-semantic-rank-residual-adapter/v78"


class PTV3DependentSemanticRankAttention(
    ObjectAwareAlignedSemanticShellPTV3Attention
):
    def _semantic_rank(
        self,
        *,
        semantic_aux: torch.Tensor,
        context: torch.Tensor,
        point_memory: Mapping[str, Any],
        query_valid: torch.Tensor,
        has_points: torch.Tensor,
    ) -> torch.Tensor:
        query_is_object = point_memory["query_is_object"].bool()
        object_evidence = query_valid & has_points & query_is_object
        rank_reference = query_valid & has_points
        compatibility = torch.tanh(
            self._center_valid(semantic_aux, rank_reference)
        ) * object_evidence.to(semantic_aux.dtype)
        ptv3_strength = torch.tanh(
            torch.linalg.vector_norm(context.float(), dim=-1)
            / math.sqrt(self.hidden_size)
        ).to(context.dtype)
        return (
            compatibility
            * ptv3_strength
            * object_evidence.to(context.dtype)
        )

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
        point_rank = torch.tanh(self._center_valid(point_aux, query_valid))
        semantic_rank = self._semantic_rank(
            semantic_aux=semantic_aux,
            context=context,
            point_memory=point_memory,
            query_valid=query_valid,
            has_points=has_points,
        )
        combined_rank = point_rank + semantic_rank
        delta = content + combined_rank.unsqueeze(-1) * self.rank_value_direction
        return delta * has_points.unsqueeze(-1).to(delta.dtype)


class MTU3DCandidateLocalPointMemoryV78(MTU3DCandidateLocalPointMemoryV77):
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
        self.fusion = PTV3DependentSemanticRankAttention(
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
                    "ptv3_dependent_object_semantic_rank_residual_after_"
                    "layer3_before_layer4_v78"
                ),
                "semantic_compatibility_modulates_candidate_hidden_residual": True,
                "semantic_residual_requires_nonzero_ptv3_context": True,
                "semantic_auxiliary_added_directly_to_deployed_logits": False,
                "semantic_rank_direction_shared_with_ptv3_candidate_rank": True,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV78System(MTU3DPTV3CandidateMemoryV77System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV78(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
