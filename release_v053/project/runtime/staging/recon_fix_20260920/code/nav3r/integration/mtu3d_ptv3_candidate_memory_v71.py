"""Rank-directed shell/semantic PTv3 residual for frozen MTU3D.

V69 showed that an auxiliary point ranker can distinguish correct from wrong
candidate memories while its generic content residual is lost by frozen MTU3D
layer 4.  V71 therefore converts the centered, PTv3-derived candidate score
into a learned hidden-state direction before that frozen layer.  It remains a
hidden-state adapter: the auxiliary score is never added to action logits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import MTU3DPTV3CandidateMemoryV32System
from .mtu3d_ptv3_candidate_memory_v70 import (
    ShellSemanticPTV3RankSupervisedLoRA,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V71_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-rank-directed-shell-adapter/v71"


class RankDirectedShellSemanticPTV3LoRA(
    ShellSemanticPTV3RankSupervisedLoRA
):
    """Expose point-derived candidate order in a trainable hidden direction."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.rank_value_direction = nn.Parameter(torch.empty(self.hidden_size))
        nn.init.normal_(self.rank_value_direction, mean=0.0, std=0.002)

    @staticmethod
    def _center_valid(
        values: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        clean = torch.where(valid, values, torch.zeros_like(values))
        center = clean.sum(dim=-1, keepdim=True) / valid.sum(
            dim=-1, keepdim=True
        ).clamp_min(1).to(values.dtype)
        return torch.where(valid, clean - center, torch.zeros_like(clean))

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        token_updated = self.token_attention(query, point_memory)
        pooled, has_points, query_valid = self._pool_content(point_memory)
        dtype = self.pool_value_projector.weight.dtype
        goal = self._goal_mean(point_memory, dtype)
        point_rank = self.point_rank_projector(pooled)
        goal_rank = self.goal_rank_projector(goal).unsqueeze(1)
        auxiliary_logits = (point_rank * goal_rank).sum(dim=-1) / math.sqrt(
            self.auxiliary_rank
        )
        auxiliary_logits = auxiliary_logits.masked_fill(
            ~query_valid, torch.finfo(auxiliary_logits.dtype).min
        )
        self.last_auxiliary_logits = auxiliary_logits

        content = self.pool_value_projector(pooled)
        content = self.point_lora_up(F.gelu(self.point_lora_down(content)))
        goal_scale = 1.0 + torch.tanh(auxiliary_logits).unsqueeze(-1)
        content = content * goal_scale

        # Candidate-specific point ranking becomes a centered hidden residual.
        # When PTv3 is zero, pooled/point_rank/auxiliary are exactly zero, so
        # this path cannot manufacture a task prior from the learned direction.
        rank_score = torch.tanh(
            self._center_valid(auxiliary_logits, query_valid)
        )
        rank_delta = rank_score.unsqueeze(-1) * self.rank_value_direction
        delta = (content + rank_delta) * has_points.unsqueeze(-1).to(dtype)

        gate_mode = str(point_memory["gate_mode"])
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        elif gate_mode == "public":
            gate = torch.tanh(self.pool_gate_raw).to(query.dtype)
        else:
            raise ValueError(f"unknown candidate-local gate mode: {gate_mode}")
        return token_updated + gate * delta.to(query.dtype)


class MTU3DCandidateLocalPointMemoryV71(nn.Module):
    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        lora_rank: int = 8,
        auxiliary_rank: int = 64,
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        if len(layers) != 4 or int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v71 requires one four-layer MTU3D encoder block")
        if layer_index != 2:
            raise ValueError("v71 is predeclared only after MTU3D layer 3")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        attention = source.multihead_attn
        self.layer_index = int(layer_index)
        self.fusion = RankDirectedShellSemanticPTV3LoRA(
            point_feature_dim=point_feature_dim,
            hidden_size=int(attention.embed_dim),
            num_heads=int(attention.num_heads),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            lora_rank=lora_rank,
            auxiliary_rank=auxiliary_rank,
        )

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) != self.layer_index:
            return query
        return self.fusion(query, point_memory)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.fusion.public_gate()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "rank_directed_shell_goal_semantic_ptv3_rank8_lora_"
                "after_layer3_before_layer4_v71"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_count_per_forward": 1,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "shell_count": self.fusion.shell_count,
            "lora_rank": self.fusion.lora_rank,
            "auxiliary_rank": self.fusion.auxiliary_rank,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "pooled_lora_value_source": (
                "goal_semantic_modulated_frozen_ptv3_per_shell_mean_max_only"
            ),
            "centered_point_rank_hidden_direction_used": True,
            "auxiliary_ranker_used_for_training_only": True,
            "auxiliary_ranker_directly_added_to_action_logits": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "global_point_pool_used": False,
            "frozen_layer4_and_original_heads_consume_update": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV71System(MTU3DPTV3CandidateMemoryV32System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        lora_rank: int = 8,
        auxiliary_rank: int = 64,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV71(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            lora_rank=lora_rank,
            auxiliary_rank=auxiliary_rank,
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        output = super()._navigation_forward(data_dict, point_memory)
        auxiliary = self.point_memory_adapter.fusion.last_auxiliary_logits
        if auxiliary is None:
            raise RuntimeError("v71 MTU3D hook did not expose auxiliary logits")
        output["ptv3_aux_ground_logits"] = auxiliary
        return output
