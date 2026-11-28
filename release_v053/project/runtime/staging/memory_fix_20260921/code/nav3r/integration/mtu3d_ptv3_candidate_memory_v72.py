"""Late rank-directed PTv3 memory for frozen MTU3D.

V72 keeps goal-conditioned token attention after layer 3, then applies the
shell/semantic PTv3 candidate residual after frozen layer 4 and immediately
before the unchanged MTU3D task heads.  This tests the diagnosed v70/v71
bottleneck without adding auxiliary scores directly to action logits.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import MTU3DPTV3CandidateMemoryV32System
from .mtu3d_ptv3_candidate_memory_v71 import (
    RankDirectedShellSemanticPTV3LoRA,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V72_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-late-rank-directed-adapter/v72"


class LateRankDirectedShellSemanticPTV3LoRA(
    RankDirectedShellSemanticPTV3LoRA
):
    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) == 2:
            return self.token_attention(query, point_memory)
        if int(layer_index) != 3:
            return query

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
        content = content * (1.0 + torch.tanh(auxiliary_logits).unsqueeze(-1))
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
        return query + gate * delta.to(query.dtype)


class MTU3DCandidateLocalPointMemoryV72(nn.Module):
    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        lora_rank: int = 8,
        auxiliary_rank: int = 64,
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        if len(layers) != 4 or int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v72 requires one four-layer MTU3D encoder block")
        source = layers[2].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        attention = source.multihead_attn
        self.fusion = LateRankDirectedShellSemanticPTV3LoRA(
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
        return self.fusion(layer_index, query, point_memory)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.fusion.public_gate()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "late_rank_directed_shell_goal_semantic_ptv3_rank8_lora_"
                "after_layers3_and4_before_original_heads_v72"
            ),
            "human_insertion_after_layers": [3, 4],
            "early_insertion_before_layer": 4,
            "late_insertion_before_original_heads": True,
            "insertion_count_per_forward": 2,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "shell_count": self.fusion.shell_count,
            "lora_rank": self.fusion.lora_rank,
            "auxiliary_rank": self.fusion.auxiliary_rank,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "late_value_source": (
                "goal_semantic_modulated_frozen_ptv3_per_shell_mean_max_only"
            ),
            "centered_point_rank_hidden_direction_used": True,
            "auxiliary_ranker_directly_added_to_action_logits": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "global_point_pool_used": False,
            "frozen_mtu3d_and_original_heads": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV72System(MTU3DPTV3CandidateMemoryV32System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        lora_rank: int = 8,
        auxiliary_rank: int = 64,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=2,
            shells=shells,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV72(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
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
            raise RuntimeError("v72 late MTU3D hook did not expose auxiliary logits")
        output["ptv3_aux_ground_logits"] = auxiliary
        return output
