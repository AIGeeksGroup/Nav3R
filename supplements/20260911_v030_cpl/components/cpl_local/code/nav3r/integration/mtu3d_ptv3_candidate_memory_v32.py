"""Identifiable candidate-local PTv3 memory for frozen MTU3D.

The adapter is called by MTU3D immediately after unified encoder layer 3
(zero-based index 2).  Its value stream is *only* a bias-free projection of
the frozen high-resolution PTv3 feature at each reconstructed point.  Goal,
same-source visual semantics, geometry, and reconstruction quality condition
attention keys or gates, but cannot manufacture an update without PTv3
content.  Consequently, removing points or zeroing PTv3 features is an exact
frozen-MTU3D baseline even after the public fusion gate has opened.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory import (
    MTU3DPTV3CandidateMemorySystem,
    _masked_mean,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V68_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-query-memory-adapter/v68"


class CandidateConditionedPTV3ValueOnlyAttention(nn.Module):
    """Cross-attend to local points without an auxiliary-only value path."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        num_heads: int,
        semantic_feature_dim: Optional[int] = None,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
    ) -> None:
        super().__init__()
        if min(point_feature_dim, hidden_size, num_heads, shell_count) < 1:
            raise ValueError("feature dimensions, heads, and shells must be positive")
        if hidden_size % num_heads:
            raise ValueError("hidden size must be divisible by attention heads")
        if coordinate_scale_m <= 0:
            raise ValueError("coordinate scale must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.semantic_feature_dim = (
            None if semantic_feature_dim is None else int(semantic_feature_dim)
        )
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)

        # No affine LayerNorm and no bias are permitted on the value path.
        # This gives the testable identity V(PTv3=0) == 0 for all parameters.
        self.point_content_norm = nn.LayerNorm(
            self.point_feature_dim, elementwise_affine=False
        )
        self.point_value_projector = nn.Linear(
            self.point_feature_dim, self.hidden_size, bias=False
        )
        self.point_value_refine = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size, bias=False),
        )

        # PTv3 content also participates in key construction, but every field
        # below affects selection/weighting only and never enters the value.
        self.point_key_projector = nn.Linear(
            self.point_feature_dim, self.hidden_size, bias=False
        )
        self.relative_key_projector = nn.Sequential(
            nn.Linear(4 + self.shell_count, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.quality_key_projector = nn.Sequential(
            nn.Linear(3, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.semantic_key_projector = (
            None
            if self.semantic_feature_dim is None
            else nn.Sequential(
                nn.LayerNorm(
                    self.semantic_feature_dim, elementwise_affine=False
                ),
                nn.Linear(
                    self.semantic_feature_dim, self.hidden_size, bias=False
                ),
            )
        )
        self.key_norm = nn.LayerNorm(self.hidden_size)

        self.query_norm = nn.LayerNorm(self.hidden_size)
        self.goal_projector = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False
        )
        self.query_projector = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False
        )
        self.output_projector = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False
        )

        # A candidate-wise quality multiplier can suppress unreliable local
        # reconstructions.  It scales PTv3-derived content and cannot create it.
        self.quality_gate = nn.Sequential(
            nn.Linear(3, max(self.hidden_size // 8, 8), bias=False),
            nn.GELU(),
            nn.Linear(max(self.hidden_size // 8, 8), 1, bias=False),
        )
        # tanh(0) is exactly zero and has a non-zero derivative.
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any],
        key: str,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return reference.new_zeros(reference.shape)
        value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(f"{key} must have shape {reference.shape}, got {value.shape}")
        return torch.nan_to_num(value)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(*tensor.shape[:-1], self.num_heads, self.head_dim)

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "query_locs",
            "query_valid",
            "goal_tokens",
            "goal_valid",
            "gate_mode",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"candidate-local point memory lacks fields: {missing}")

        features = point_memory["local_backbone_features"]
        point_locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell_index = point_memory["local_shell_index"].long()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        goal_tokens = point_memory["goal_tokens"]
        goal_valid = point_memory["goal_valid"].bool()
        gate_mode = str(point_memory["gate_mode"])

        if query.ndim != 3 or features.ndim != 4:
            raise ValueError("query must be [B,Q,C] and local features [B,Q,K,D]")
        if query.shape[:2] != features.shape[:2]:
            raise ValueError("candidate count differs between MTU3D and point memory")
        if query.shape[-1] != self.hidden_size:
            raise ValueError("MTU3D query hidden size does not match adapter")
        if features.shape[-1] != self.point_feature_dim:
            raise ValueError("PTv3 feature dimension does not match adapter")
        if point_locs.shape != (*features.shape[:3], 3):
            raise ValueError("local point locations must be [B,Q,K,3]")
        if distance.shape != features.shape[:3] or point_valid.shape != features.shape[:3]:
            raise ValueError("local distance/mask shapes do not match")
        if shell_index.shape != features.shape[:3]:
            raise ValueError("local shell indices do not match")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("candidate locations must be [B,Q,>=3]")
        if query_valid.shape != query.shape[:2]:
            raise ValueError("candidate validity mask does not match")
        if goal_tokens.ndim != 3 or goal_tokens.shape[0] != query.shape[0]:
            raise ValueError("goal tokens must be [B,L,C]")
        if goal_tokens.shape[-1] != self.hidden_size or goal_valid.shape != goal_tokens.shape[:2]:
            raise ValueError("goal token dimensions or mask do not match")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown candidate-local gate mode: {gate_mode}")

        point_valid = point_valid & query_valid.unsqueeze(-1)
        active = query_valid & point_valid.any(dim=-1)
        if not bool(active.any()):
            return query

        parameter_dtype = self.point_value_projector.weight.dtype
        clean_features = torch.nan_to_num(features).to(parameter_dtype)
        clean_points = torch.nan_to_num(point_locs).to(parameter_dtype)
        clean_queries = torch.nan_to_num(query_locs[..., :3]).to(parameter_dtype)
        clean_distance = torch.nan_to_num(distance).to(parameter_dtype)
        normalized_content = self.point_content_norm(clean_features)

        # The sole attention value source.
        values = self.point_value_projector(normalized_content)
        values = values + self.point_value_refine(values)
        values = values * point_valid.unsqueeze(-1).to(values.dtype)

        relative_xyz = (
            clean_points - clean_queries.unsqueeze(-2)
        ) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell_index.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(parameter_dtype)
        shell_one_hot = shell_one_hot * point_valid.unsqueeze(-1).to(parameter_dtype)
        relative = torch.cat(
            (relative_xyz, relative_distance, shell_one_hot), dim=-1
        )

        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp(0.0, 1.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(point_valid.any()):
            age = age / age[point_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observation_count, age), dim=-1)

        keys = self.point_key_projector(normalized_content)
        keys = keys + self.relative_key_projector(relative)
        keys = keys + self.quality_key_projector(quality)
        semantic = point_memory.get("local_semantic_features")
        if semantic is not None:
            if self.semantic_key_projector is None:
                raise ValueError("semantic features supplied without semantic key projector")
            if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
                raise ValueError("candidate-local semantic feature shape does not match")
            semantic_mask = point_memory.get("local_semantic_mask", point_valid)
            semantic_mask = torch.as_tensor(
                semantic_mask, device=point_valid.device, dtype=torch.bool
            )
            if semantic_mask.shape != point_valid.shape:
                raise ValueError("local semantic mask shape does not match")
            semantic_mask = semantic_mask & point_valid
            semantic_key = self.semantic_key_projector(
                torch.nan_to_num(semantic).to(parameter_dtype)
            )
            keys = keys + semantic_key * semantic_mask.unsqueeze(-1).to(parameter_dtype)
        keys = self.key_norm(keys)

        goal_context = _masked_mean(goal_tokens.to(parameter_dtype), goal_valid)
        conditioned_query = self.query_norm(
            query.to(parameter_dtype)
            + self.goal_projector(goal_context).unsqueeze(1)
        )
        projected_query = self.query_projector(conditioned_query)

        batch_size, query_count, local_count = point_valid.shape
        flat_active = active.reshape(-1)
        active_query = projected_query.reshape(-1, self.hidden_size)[flat_active]
        active_keys = keys.reshape(-1, local_count, self.hidden_size)[flat_active]
        active_values = values.reshape(-1, local_count, self.hidden_size)[flat_active]
        active_mask = point_valid.reshape(-1, local_count)[flat_active]

        q_heads = self._split_heads(active_query).transpose(0, 1).unsqueeze(2)
        k_heads = self._split_heads(active_keys).permute(0, 2, 1, 3)
        v_heads = self._split_heads(active_values).permute(0, 2, 1, 3)
        # q_heads starts [H,N,1,D]; use [N,H,1,D] for a conventional batch.
        q_heads = q_heads.transpose(0, 1)
        scores = torch.matmul(q_heads, k_heads.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )
        scores = scores.masked_fill(
            ~active_mask[:, None, None, :], torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, v_heads).squeeze(2)
        attended = attended.reshape(-1, self.hidden_size)
        active_delta = self.output_projector(attended)

        quality_summary = _masked_mean(quality, point_valid)
        quality_multiplier = 2.0 * torch.sigmoid(
            self.quality_gate(quality_summary)
        )
        active_quality = quality_multiplier.reshape(-1, 1)[flat_active]
        active_delta = active_delta * active_quality

        delta = torch.zeros_like(query, dtype=parameter_dtype)
        delta.reshape(-1, self.hidden_size)[flat_active] = active_delta
        delta = delta.to(query.dtype)
        if gate_mode == "raw":
            gate = query.new_ones(())
        elif gate_mode == "off":
            gate = query.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(query.dtype)
        return query + gate * delta

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)


class MTU3DCandidateLocalPointMemoryV32(nn.Module):
    """One identifiable update after layer 3 and before frozen layer 4."""

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
    ) -> None:
        super().__init__()
        encoder = navigation_model.unified_encoder
        layers = encoder.unified_encoder
        if len(layers) != 4:
            raise ValueError(f"v32 requires exactly four MTU3D layers, got {len(layers)}")
        if int(getattr(encoder, "num_blocks", 1)) != 1:
            raise ValueError("v32 requires one MTU3D encoder block for one insertion")
        if layer_index != 2:
            raise ValueError("v32 is predeclared only after layer 3 (zero-based 2)")
        source = layers[layer_index].memory2ca.get("mv")
        if source is None:
            raise ValueError("MTU3D layer 3 has no mv cross-attention")
        source_attention = source.multihead_attn
        self.layer_index = int(layer_index)
        self.fusion = CandidateConditionedPTV3ValueOnlyAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source_attention.embed_dim),
            num_heads=int(source_attention.num_heads),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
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
        return self.fusion.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "candidate_conditioned_highres_ptv3_value_only_"
                "after_layer3_before_layer4_v32"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_after_zero_based_layer": self.layer_index,
            "insertion_before_zero_based_layer": self.layer_index + 1,
            "insertion_count_per_forward": 1,
            "point_feature_dim": self.fusion.point_feature_dim,
            "hidden_size": self.fusion.hidden_size,
            "attention_heads": self.fusion.num_heads,
            "semantic_feature_dim": self.fusion.semantic_feature_dim,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "attention_key_sources": [
                "frozen_ptv3_backbone",
                "same_source_mtu3d_visual_semantics",
                "relative_metric_geometry",
                "reconstruction_quality",
            ],
            "auxiliary_conditioning_can_generate_value_without_ptv3": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "query_goal_only_residual_path": False,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "frozen_layer4_and_original_heads_consume_update": True,
            "public_gate": float(self.fusion.public_gate().detach().cpu()),
        }


class MTU3DPTV3CandidateMemoryV32System(MTU3DPTV3CandidateMemorySystem):
    """Use the v32 adapter with the existing causal cache/runtime contract."""

    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV32(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
        )
