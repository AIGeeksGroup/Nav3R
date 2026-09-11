"""Frozen category-probe gated dual-insertion PTv3 LoRA for MTU3D.

V32/V33 established that point information present before MTU3D layer 4 can
be attenuated or re-ranked by that frozen layer.  V34 therefore keeps the
identifiable token update after layer 3 and adds a rank-8, PTv3-content-only
residual after layer 4 but before the unchanged MTU3D heads.  A scene-disjoint
ObjectNav category probe, trained only on official train decisions, is frozen
and used solely to gate that late residual.
"""

from __future__ import annotations

import hashlib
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


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(f"{value.dtype}:{tuple(value.shape)}\n".encode())
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class FrozenCategoryProbeDualInsertionLoRA(nn.Module):
    """Layer-3 token attention and layer-4 rank-8 PTv3 residual."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        num_heads: int,
        semantic_feature_dim: Optional[int],
        shell_count: int,
        category_probe_weight: torch.Tensor,
        categories: Sequence[str],
        probe_checkpoint_sha256: str,
        lora_rank: int = 8,
    ) -> None:
        super().__init__()
        probe_weight = torch.as_tensor(category_probe_weight).float().contiguous()
        pooled_dim = 2 * int(point_feature_dim)
        if probe_weight.ndim != 2 or probe_weight.shape[1] != pooled_dim:
            raise ValueError("frozen category probe shape does not match PTv3 mean+max")
        if len(categories) != probe_weight.shape[0] or len(set(categories)) != len(categories):
            raise ValueError("frozen category probe labels are invalid")
        if lora_rank < 1:
            raise ValueError("point LoRA rank must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.semantic_feature_dim = semantic_feature_dim
        self.lora_rank = int(lora_rank)
        self.categories = tuple(str(value) for value in categories)
        self.probe_checkpoint_sha256 = str(probe_checkpoint_sha256)
        self.register_buffer("frozen_category_probe_weight", probe_weight)
        self.frozen_category_probe_tensor_sha256 = _tensor_sha256(probe_weight)

        self.early_token_attention = CandidateConditionedPTV3ValueOnlyAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            num_heads=num_heads,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
        )
        self.pool_norm = nn.LayerNorm(pooled_dim, elementwise_affine=False)
        self.late_value_projector = nn.Linear(
            pooled_dim, hidden_size, bias=False
        )
        self.late_lora_down = nn.Linear(hidden_size, lora_rank, bias=False)
        self.late_lora_up = nn.Linear(lora_rank, hidden_size, bias=False)
        self.late_gate_raw = nn.Parameter(torch.zeros(()))
        self.last_auxiliary_logits: Optional[torch.Tensor] = None

    def _pool(
        self, point_memory: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = point_memory["local_backbone_features"]
        point_valid = point_memory["local_point_mask"].bool()
        query_valid = point_memory["query_valid"].bool()
        point_valid = point_valid & query_valid.unsqueeze(-1)
        dtype = self.late_value_projector.weight.dtype
        clean = torch.nan_to_num(features).to(dtype)
        count = point_valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
        mean = (clean * point_valid.unsqueeze(-1).to(dtype)).sum(dim=-2) / count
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

    def _probe_logits(
        self,
        pooled: torch.Tensor,
        query_valid: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        category = point_memory.get("goal_category_index")
        if category is None:
            raise KeyError("v34 requires the official ObjectNav goal category index")
        category = torch.as_tensor(
            category, device=pooled.device, dtype=torch.long
        ).reshape(-1)
        if category.shape != (pooled.shape[0],):
            raise ValueError("goal category index must be [B]")
        if bool(((category < 0) | (category >= len(self.categories))).any()):
            raise ValueError("goal category index is outside frozen probe vocabulary")
        weight = self.frozen_category_probe_weight.to(
            device=pooled.device, dtype=pooled.dtype
        )[category]
        logits = (pooled * weight.unsqueeze(1)).sum(dim=-1) / math.sqrt(
            pooled.shape[-1]
        )
        return logits.masked_fill(
            ~query_valid, torch.finfo(logits.dtype).min
        )

    @staticmethod
    def _center_valid_scores(
        logits: torch.Tensor, query_valid: torch.Tensor
    ) -> torch.Tensor:
        clean = torch.where(query_valid, logits, torch.zeros_like(logits))
        center = clean.sum(dim=-1, keepdim=True) / query_valid.sum(
            dim=-1, keepdim=True
        ).clamp_min(1).to(logits.dtype)
        return torch.where(query_valid, clean - center, torch.zeros_like(clean))

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) == 2:
            return self.early_token_attention(query, point_memory)
        if int(layer_index) != 3:
            return query

        pooled, has_points, query_valid = self._pool(point_memory)
        probe_logits = self._probe_logits(pooled, query_valid, point_memory)
        self.last_auxiliary_logits = probe_logits
        centered_score = self._center_valid_scores(probe_logits, query_valid)
        content = self.late_value_projector(pooled)
        content = self.late_lora_up(F.gelu(self.late_lora_down(content)))
        # The frozen probe changes only the signed scale of PTv3-derived
        # content.  It cannot create a residual when PTv3 content is zero.
        content = content * torch.tanh(centered_score).unsqueeze(-1)
        content = content * has_points.unsqueeze(-1).to(content.dtype)
        gate_mode = str(point_memory["gate_mode"])
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        elif gate_mode == "public":
            gate = torch.tanh(self.late_gate_raw).to(query.dtype)
        else:
            raise ValueError(f"unknown candidate-local gate mode: {gate_mode}")
        return query + gate * content.to(query.dtype)

    def public_gate(self) -> torch.Tensor:
        return torch.stack(
            (
                self.early_token_attention.public_gate().abs(),
                torch.tanh(self.late_gate_raw).abs(),
            )
        ).max()


class MTU3DCandidateLocalPointMemoryV34(nn.Module):
    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int,
        semantic_feature_dim: Optional[int],
        category_probe_weight: torch.Tensor,
        categories: Sequence[str],
        probe_checkpoint_sha256: str,
        lora_rank: int = 8,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        if len(layers) != 4 or int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v34 requires one four-layer MTU3D encoder block")
        source = layers[2].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        attention = source.multihead_attn
        self.fusion = FrozenCategoryProbeDualInsertionLoRA(
            point_feature_dim=point_feature_dim,
            hidden_size=int(attention.embed_dim),
            num_heads=int(attention.num_heads),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            category_probe_weight=category_probe_weight,
            categories=categories,
            probe_checkpoint_sha256=probe_checkpoint_sha256,
            lora_rank=lora_rank,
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
                "frozen_category_probe_gated_ptv3_rank8_lora_"
                "after_layers3_and4_before_original_heads_v34"
            ),
            "human_insertion_after_layers": [3, 4],
            "zero_based_injection_layers": [2, 3],
            "late_insertion_before_original_heads": True,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "lora_rank": self.fusion.lora_rank,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "late_lora_value_source": "frozen_ptv3_backbone_mean_max_only",
            "frozen_category_probe_used_as_gate_only": True,
            "frozen_category_probe_categories": list(self.fusion.categories),
            "frozen_category_probe_checkpoint_sha256": (
                self.fusion.probe_checkpoint_sha256
            ),
            "frozen_category_probe_tensor_sha256": (
                self.fusion.frozen_category_probe_tensor_sha256
            ),
            "frozen_category_probe_directly_added_to_action_logits": False,
            "frozen_category_probe_influences_point_residual": True,
            "auxiliary_conditioning_can_generate_value_without_ptv3": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "query_goal_only_residual_path": False,
            "global_point_pool_used": False,
            "per_candidate_ptv3_mean_max_used": True,
            "point_tokens_appended_to_mv": False,
            "base_mtu3d_and_original_heads_frozen": True,
            "public_gate": float(self.public_fusion_scale().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV34System(MTU3DPTV3CandidateMemoryV32System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        category_probe_weight: torch.Tensor,
        categories: Sequence[str],
        probe_checkpoint_sha256: str,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=2,
            shells=shells,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV34(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            category_probe_weight=category_probe_weight,
            categories=categories,
            probe_checkpoint_sha256=probe_checkpoint_sha256,
            lora_rank=lora_rank,
            shell_count=len(self.shells),
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        if "nav3r_goal_category_index" not in data_dict:
            raise KeyError("v34 batch lacks official ObjectNav goal category index")
        point_memory["goal_category_index"] = data_dict[
            "nav3r_goal_category_index"
        ]
        output = super()._navigation_forward(data_dict, point_memory)
        auxiliary = self.point_memory_adapter.fusion.last_auxiliary_logits
        if auxiliary is None:
            raise RuntimeError("v34 late hook did not expose frozen probe logits")
        output["ptv3_aux_ground_logits"] = auxiliary
        return output
