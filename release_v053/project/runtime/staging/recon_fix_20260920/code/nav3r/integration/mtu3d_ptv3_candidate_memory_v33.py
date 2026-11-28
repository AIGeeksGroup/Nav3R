"""Rank-supervised point-memory LoRA after MTU3D layer 3.

V33 keeps the identifiable V32 token attention and adds a per-candidate PTv3
mean/max content branch.  A category-conditioned auxiliary ranker is exposed
only for training; deployed predictions still come exclusively from frozen
MTU3D layer 4 and its original heads.  Every update value remains a bias-free
function of frozen PTv3 content, so PTv3=0 is an exact baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import (
    CandidateConditionedPTV3ValueOnlyAttention,
    MTU3DPTV3CandidateMemoryV32System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V69_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-rank-supervised-lora-adapter/v69"


class CandidatePTV3RankSupervisedLoRA(nn.Module):
    """Token attention plus a low-rank pooled-content query update."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        num_heads: int,
        semantic_feature_dim: Optional[int],
        shell_count: int,
        lora_rank: int = 8,
        auxiliary_rank: int = 64,
    ) -> None:
        super().__init__()
        if min(lora_rank, auxiliary_rank) < 1:
            raise ValueError("LoRA and auxiliary ranks must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.semantic_feature_dim = semantic_feature_dim
        self.lora_rank = int(lora_rank)
        self.auxiliary_rank = int(auxiliary_rank)
        self.token_attention = CandidateConditionedPTV3ValueOnlyAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            num_heads=num_heads,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
        )
        pooled_dim = 2 * self.point_feature_dim
        self.pool_norm = nn.LayerNorm(pooled_dim, elementwise_affine=False)
        self.pool_value_projector = nn.Linear(
            pooled_dim, self.hidden_size, bias=False
        )
        self.point_lora_down = nn.Linear(
            self.hidden_size, self.lora_rank, bias=False
        )
        self.point_lora_up = nn.Linear(
            self.lora_rank, self.hidden_size, bias=False
        )
        self.point_rank_projector = nn.Linear(
            pooled_dim, self.auxiliary_rank, bias=False
        )
        self.goal_rank_projector = nn.Linear(
            self.hidden_size, self.auxiliary_rank, bias=False
        )
        self.pool_gate_raw = nn.Parameter(torch.zeros(()))
        self.last_auxiliary_logits: Optional[torch.Tensor] = None

    def _pool_content(
        self, point_memory: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = point_memory["local_backbone_features"]
        point_valid = point_memory["local_point_mask"].bool()
        query_valid = point_memory["query_valid"].bool()
        point_valid = point_valid & query_valid.unsqueeze(-1)
        dtype = self.pool_value_projector.weight.dtype
        clean = torch.nan_to_num(features).to(dtype)
        count = point_valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
        mean = (
            clean * point_valid.unsqueeze(-1).to(dtype)
        ).sum(dim=-2) / count
        maximum = clean.masked_fill(
            ~point_valid.unsqueeze(-1), torch.finfo(dtype).min
        ).amax(dim=-2)
        maximum = torch.where(
            point_valid.any(dim=-1, keepdim=True),
            maximum,
            torch.zeros_like(maximum),
        )
        pooled = self.pool_norm(torch.cat((mean, maximum), dim=-1))
        pooled = pooled * query_valid.unsqueeze(-1).to(dtype)
        return pooled, point_valid.any(dim=-1), query_valid

    @staticmethod
    def _goal_mean(point_memory: Mapping[str, Any], dtype: torch.dtype) -> torch.Tensor:
        tokens = point_memory["goal_tokens"].to(dtype)
        valid = point_memory["goal_valid"].bool()
        return (
            torch.nan_to_num(tokens) * valid.unsqueeze(-1).to(dtype)
        ).sum(dim=-2) / valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)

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
        # Goal/category affects only how PTv3-derived content is scaled.  With
        # PTv3=0, both ``content`` and the final delta remain exactly zero.
        goal_scale = 1.0 + torch.tanh(auxiliary_logits).unsqueeze(-1)
        delta = content * goal_scale
        delta = delta * has_points.unsqueeze(-1).to(delta.dtype)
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

    def public_gate(self) -> torch.Tensor:
        gates = torch.stack(
            (
                self.token_attention.public_gate().abs(),
                torch.tanh(self.pool_gate_raw).abs(),
            )
        )
        return gates.max()


class MTU3DCandidateLocalPointMemoryV33(nn.Module):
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
            raise ValueError("v33 requires one four-layer MTU3D encoder block")
        if layer_index != 2:
            raise ValueError("v33 is predeclared only after layer 3")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        attention = source.multihead_attn
        self.layer_index = int(layer_index)
        self.fusion = CandidatePTV3RankSupervisedLoRA(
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
                "candidate_ptv3_token_attention_meanmax_rank8_lora_"
                "aux_rank_supervision_after_layer3_before_layer4_v33"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_after_zero_based_layer": 2,
            "insertion_before_zero_based_layer": 3,
            "insertion_count_per_forward": 1,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "pooled_lora_value_source": "frozen_ptv3_backbone_mean_max_only",
            "lora_rank": self.fusion.lora_rank,
            "auxiliary_rank": self.fusion.auxiliary_rank,
            "auxiliary_ranker_used_for_training_only": True,
            "auxiliary_ranker_used_for_deployed_action": False,
            "auxiliary_conditioning_can_generate_value_without_ptv3": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "query_goal_only_residual_path": False,
            "global_point_pool_used": False,
            "per_candidate_ptv3_mean_max_used": True,
            "point_tokens_appended_to_mv": False,
            "frozen_layer4_and_original_heads_consume_update": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV33System(MTU3DPTV3CandidateMemoryV32System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV33(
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
            raise RuntimeError("v33 MTU3D hook did not expose auxiliary candidate logits")
        output["ptv3_aux_ground_logits"] = auxiliary
        return output
