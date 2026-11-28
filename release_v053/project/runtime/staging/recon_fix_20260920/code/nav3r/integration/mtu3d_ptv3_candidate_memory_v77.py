"""Object-aware semantic gating for the aligned v76 point memory.

MTU3D explicitly marks every synchronized candidate as a real object or a
frontier.  Target-category segment semantics are meaningful for real-object
candidates, but v76 also injected them into frontier local attention.  V77
keeps the same frozen models, PTv3 value path, insertion point and trainable
rank, while masking semantic keys for frontier candidates.  Frontier queries
therefore remain geometry/PTv3 conditioned rather than receiving an
ill-defined object-semantic perturbation.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v76 import (
    AlignedSemanticShellPTV3Attention,
    MTU3DCandidateLocalPointMemoryV76,
    MTU3DPTV3CandidateMemoryV76System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V77_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-object-aware-semantic-adapter/v77"


class ObjectAwareAlignedSemanticShellPTV3Attention(
    AlignedSemanticShellPTV3Attention
):
    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        query_is_object = point_memory.get("query_is_object")
        if not torch.is_tensor(query_is_object):
            raise KeyError("v77 requires MTU3D's real-object candidate mask")
        if query_is_object.shape != query.shape[:2]:
            raise ValueError("v77 real-object candidate mask shape mismatch")
        memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        memory["local_semantic_mask"] = (
            memory["local_semantic_mask"].bool()
            & query_is_object.bool().unsqueeze(-1)
        )
        return super().forward(query, memory)


class MTU3DCandidateLocalPointMemoryV77(MTU3DCandidateLocalPointMemoryV76):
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
        self.fusion = ObjectAwareAlignedSemanticShellPTV3Attention(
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
                    "object_aware_aligned_semantic_candidate_local_shell_"
                    "ptv3_attention_after_layer3_before_layer4_v77"
                ),
                "object_semantics_applied_to_real_object_candidates_only": True,
                "frontier_candidates_use_ptv3_geometry_without_object_semantics": True,
                "candidate_type_source": "frozen_mtu3d_real_obj_pad_masks",
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV77System(MTU3DPTV3CandidateMemoryV76System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV77(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        query_is_object = data_dict.get("real_obj_pad_masks")
        if not torch.is_tensor(query_is_object):
            raise KeyError("v77 MTU3D batch lacks real_obj_pad_masks")
        memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        memory["query_is_object"] = query_is_object.bool()
        return super()._navigation_forward(data_dict, memory)

