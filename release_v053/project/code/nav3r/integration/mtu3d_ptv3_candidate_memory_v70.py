"""Shell-structured, goal-semantic PTv3 memory for frozen MTU3D.

V70 removes the geometry-blind mean/max shortcut diagnosed in v69.  Each
candidate is represented by separate mean/max PTv3 summaries for the declared
metric shells.  Frozen same-source MTU3D visual semantics are compared with
the same-forward frozen goal tokens and multiplicatively modulate PTv3 values.
Neither coordinates nor semantics can create a residual when PTv3 is zero.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import MTU3DPTV3CandidateMemoryV32System
from .mtu3d_ptv3_candidate_memory_v33 import CandidatePTV3RankSupervisedLoRA
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V70_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-shell-semantic-lora-adapter/v70"


class ShellSemanticPTV3RankSupervisedLoRA(CandidatePTV3RankSupervisedLoRA):
    """Rank-supervised PTv3 residual that cannot discard shell structure."""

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
        if semantic_feature_dim != hidden_size:
            raise ValueError(
                "v70 requires same-source semantics and goal tokens in the "
                "same frozen MTU3D hidden space"
            )
        super().__init__(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            num_heads=num_heads,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            lora_rank=lora_rank,
            auxiliary_rank=auxiliary_rank,
        )
        self.shell_count = int(shell_count)
        pooled_dim = 2 * self.point_feature_dim * self.shell_count
        # Replace the geometry-blind v69 pooling layers with shell-preserving
        # projections.  All value-path layers remain bias-free.
        self.pool_norm = nn.LayerNorm(pooled_dim, elementwise_affine=False)
        self.pool_value_projector = nn.Linear(
            pooled_dim, self.hidden_size, bias=False
        )
        self.point_rank_projector = nn.Linear(
            pooled_dim, self.auxiliary_rank, bias=False
        )

    def _semantic_multiplier(
        self,
        point_memory: Mapping[str, Any],
        *,
        dtype: torch.dtype,
        point_valid: torch.Tensor,
    ) -> torch.Tensor:
        semantic = point_memory.get("local_semantic_features")
        semantic_mask = point_memory.get("local_semantic_mask")
        if semantic is None or semantic_mask is None:
            return point_valid.to(dtype)
        semantic = torch.nan_to_num(semantic).to(dtype)
        semantic_mask = torch.as_tensor(
            semantic_mask, device=point_valid.device, dtype=torch.bool
        )
        if semantic.shape[:-1] != point_valid.shape:
            raise ValueError("v70 local semantic tensor shape does not match points")
        if semantic.shape[-1] != self.hidden_size:
            raise ValueError("v70 semantic feature dimension is not MTU3D hidden size")
        goal = self._goal_mean(point_memory, dtype)
        semantic_unit = F.normalize(semantic, dim=-1, eps=1.0e-6)
        goal_unit = F.normalize(goal, dim=-1, eps=1.0e-6).unsqueeze(1).unsqueeze(1)
        relevance = (semantic_unit * goal_unit).sum(dim=-1)
        relevance = torch.where(
            semantic_mask & point_valid,
            relevance,
            torch.zeros_like(relevance),
        )
        # Same-source goal relevance can only scale frozen PTv3 content.  A
        # missing semantic binding is neutral (multiplier 1), not zero evidence.
        return (1.0 + torch.tanh(relevance)) * point_valid.to(dtype)

    def _pool_content(
        self, point_memory: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = point_memory["local_backbone_features"]
        point_valid = point_memory["local_point_mask"].bool()
        query_valid = point_memory["query_valid"].bool()
        shell_index = point_memory["local_shell_index"].long()
        if shell_index.shape != point_valid.shape:
            raise ValueError("v70 shell indices do not match local point mask")
        point_valid = point_valid & query_valid.unsqueeze(-1)
        dtype = self.pool_value_projector.weight.dtype
        clean = torch.nan_to_num(features).to(dtype)
        multiplier = self._semantic_multiplier(
            point_memory, dtype=dtype, point_valid=point_valid
        )
        clean = clean * multiplier.unsqueeze(-1)

        summaries = []
        for shell in range(self.shell_count):
            mask = point_valid & (shell_index == shell)
            count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
            mean = (clean * mask.unsqueeze(-1).to(dtype)).sum(dim=-2) / count
            maximum = clean.masked_fill(
                ~mask.unsqueeze(-1), torch.finfo(dtype).min
            ).amax(dim=-2)
            maximum = torch.where(
                mask.any(dim=-1, keepdim=True),
                maximum,
                torch.zeros_like(maximum),
            )
            summaries.extend((mean, maximum))
        pooled = self.pool_norm(torch.cat(summaries, dim=-1))
        pooled = pooled * query_valid.unsqueeze(-1).to(dtype)
        return pooled, point_valid.any(dim=-1), query_valid


class MTU3DCandidateLocalPointMemoryV70(nn.Module):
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
            raise ValueError("v70 requires one four-layer MTU3D encoder block")
        if layer_index != 2:
            raise ValueError("v70 is predeclared only after MTU3D layer 3")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        attention = source.multihead_attn
        self.layer_index = int(layer_index)
        self.fusion = ShellSemanticPTV3RankSupervisedLoRA(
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
                "candidate_shell_structured_goal_semantic_ptv3_rank8_lora_"
                "aux_rank_after_layer3_before_layer4_v70"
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
            "coordinate_structure_must_enter_shell_membership": True,
            "same_source_semantics_multiply_ptv3_values": True,
            "auxiliary_ranker_used_for_training_only": True,
            "auxiliary_ranker_used_for_deployed_action": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "global_point_pool_used": False,
            "frozen_layer4_and_original_heads_consume_update": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV70System(MTU3DPTV3CandidateMemoryV32System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV70(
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
            raise RuntimeError("v70 MTU3D hook did not expose auxiliary logits")
        output["ptv3_aux_ground_logits"] = auxiliary
        return output
