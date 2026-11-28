"""Direct candidate-local PTv3 logit residuals for frozen MTU3D.

The v26 internal-query adapter proved able to change hidden states and losses,
but those changes were often attenuated or distorted by the remaining frozen
MTU3D layers and task heads.  This module keeps both pretrained networks
frozen and binds the same high-resolution PTv3 neighbourhood to every MTU3D
candidate, then applies an evidence-only residual directly to the frozen
grounding and decision logits.

No scene-wide point feature is pooled.  The only pooling is over already
candidate-bound evidence for the two-way object/frontier decision.  A zero
gate or an empty point neighbourhood is exactly the frozen MTU3D baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_bridge import FixedLogitCalibrator
from .mtu3d_ptv3_candidate_memory import CandidateLocalPTV3CrossAttention
from .ptv3_candidate_local import (
    DEFAULT_LOCAL_SHELLS,
    attach_same_source_segment_semantics,
    bind_highres_ptv3_to_candidates,
)
from .ptv3_token_encoder import PTV3TokenEncoder


def _clone_tensor_container(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_tensor_container(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_tensor_container(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_tensor_container(item) for item in value)
    return value


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    valid = valid.bool()
    weighted = values * valid.unsqueeze(-1).to(values.dtype)
    denominator = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(values.dtype)
    return weighted.sum(dim=-2) / denominator


class CandidateLocalPTV3DirectLogitResidual(nn.Module):
    """Convert candidate-bound PTv3 evidence into causal MTU3D logit deltas."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        num_heads: int,
        semantic_feature_dim: Optional[int] = None,
        semantic_features_preencoded_by_mtu3d: bool = False,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.evidence_encoder = CandidateLocalPTV3CrossAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            num_heads=num_heads,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
        )
        self.semantic_features_preencoded_by_mtu3d = bool(
            semantic_features_preencoded_by_mtu3d
        )
        if self.semantic_features_preencoded_by_mtu3d:
            if semantic_feature_dim != hidden_size:
                raise ValueError(
                    "frozen MTU3D-aligned semantics must match its hidden size"
                )
            # The frozen official mv_encoder has already projected the online
            # segment feature into MTU3D's 768-D hidden space.  Preserve that
            # alignment instead of learning a second unconstrained projector
            # from only a few hundred navigation decisions.
            self.evidence_encoder.semantic_projector = nn.Identity()
        # Bias-free heads preserve the exact-zero evidence invariant.  The
        # decision head sees separate frontier/object evidence summaries; this
        # lets point evidence correct STOP without using target coordinates.
        self.ground_head = nn.Linear(hidden_size, 1, bias=False)
        self.decision_head = nn.Linear(hidden_size * 2, 2, bias=False)

    @property
    def fusion(self) -> CandidateLocalPTV3CrossAttention:
        """Compatibility alias used by training/audit utilities."""

        return self.evidence_encoder

    def _evidence_delta(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        memory = _clone_tensor_container(dict(point_memory))
        # The frozen final MTU3D candidate query is already goal conditioned.
        # Supplying a zero auxiliary prompt avoids a second language path while
        # retaining v26's null-memory subtraction inside the evidence encoder.
        memory["goal_tokens"] = query.new_zeros(
            (query.shape[0], 1, query.shape[-1])
        )
        memory["goal_valid"] = torch.ones(
            (query.shape[0], 1), dtype=torch.bool, device=query.device
        )
        memory["gate_mode"] = "raw"
        return self.evidence_encoder(query, memory) - query

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
        *,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown direct residual gate mode: {gate_mode}")
        query_valid = point_memory["query_valid"].bool()
        local_has = point_memory["local_has_evidence"].bool()
        active = query_valid & local_has
        if real_object_mask.shape != active.shape:
            raise ValueError("real-object mask does not match candidate evidence")

        frozen_query = query.detach()
        evidence = self._evidence_delta(frozen_query, point_memory)
        evidence = evidence * active.unsqueeze(-1).to(evidence.dtype)
        normalized = F.layer_norm(evidence, (self.hidden_size,))
        ground_raw = self.ground_head(normalized).squeeze(-1)
        ground_raw = ground_raw * active.to(ground_raw.dtype)

        object_active = active & real_object_mask.bool()
        frontier_active = active & ~real_object_mask.bool()
        frontier_summary = _masked_mean(evidence, frontier_active)
        object_summary = _masked_mean(evidence, object_active)
        decision_input = torch.cat((frontier_summary, object_summary), dim=-1)
        decision_input = F.layer_norm(decision_input, (self.hidden_size * 2,))
        decision_raw = self.decision_head(decision_input)
        decision_raw = decision_raw * active.any(dim=-1, keepdim=True).to(
            decision_raw.dtype
        )

        if gate_mode == "raw":
            gate = ground_raw.new_ones(())
        elif gate_mode == "off":
            gate = ground_raw.new_zeros(())
        else:
            gate = self.evidence_encoder.public_gate().to(ground_raw.dtype)
        return {
            "ground_delta": gate * ground_raw,
            "decision_delta": gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "active": active,
            "gate": gate,
        }

    def public_fusion_scale(self) -> torch.Tensor:
        return self.evidence_encoder.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        encoder = self.evidence_encoder
        semantic_enabled = encoder.semantic_feature_dim is not None
        mtu3d_aligned = self.semantic_features_preencoded_by_mtu3d
        return {
            "architecture": (
                "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                "semantic_direct_causal_logit_residual_v29"
                if mtu3d_aligned
                else
                "candidate_local_highres_ptv3_same_source_semantic_"
                "direct_causal_logit_residual_v28"
                if semantic_enabled
                else "candidate_local_highres_ptv3_direct_causal_logit_residual_v27"
            ),
            "fusion_site": "after_frozen_mtu3d_ground_and_decision_heads",
            "query_source": "frozen_mtu3d_final_goal_conditioned_candidate_queries",
            "point_feature_dim": encoder.point_feature_dim,
            "hidden_size": encoder.hidden_size,
            "attention_heads": encoder.num_heads,
            "semantic_feature_dim": encoder.semantic_feature_dim,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "candidate_evidence_pool_for_decision": (
                "separate_masked_mean_frontier_and_object_candidate_evidence"
            ),
            "ground_residual_is_candidate_local": True,
            "null_memory_response_subtracted": True,
            "query_goal_only_residual_path": False,
            "zero_gate_exact_frozen_baseline": True,
            "empty_evidence_exact_frozen_baseline": True,
            "same_source_mtu3d_rgb_semantic_lifting": semantic_enabled,
            "semantic_lifting_uses_goal_or_teacher": False,
            "same_source_rgb_segment_semantics": semantic_enabled,
            "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": (
                mtu3d_aligned
            ),
            "semantic_lifting_uses_goal_coordinates": False,
            "semantic_lifting_uses_teacher_labels": False,
            "public_gate": float(encoder.public_gate().detach().cpu()),
        }


class CandidateLocalPTV3LowRankCompatibilityResidual(nn.Module):
    """Low-capacity target/semantic/PTv3 compatibility for v30.

    The v28/v29 attention adapters had enough freedom to turn any non-empty
    memory into a useful generic bias.  This module instead exposes only two
    explicit token-level similarities: a shared low-rank residual metric for
    the frozen MTU3D query and same-source segment semantics, and a rank-r
    bilinear match between the query and the frozen PTv3 feature.  Candidate
    scores are fixed masked mean/max summaries of their own local tokens.
    """

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        semantic_feature_dim: int,
        rank: int = 32,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if semantic_feature_dim != hidden_size:
            raise ValueError("v30 requires frozen MTU3D-aligned semantic features")
        if rank < 1 or rank > min(point_feature_dim, hidden_size):
            raise ValueError("v30 compatibility rank is invalid")
        if shell_count < 1 or coordinate_scale_m <= 0 or lora_alpha <= 0:
            raise ValueError("v30 shell/coordinate/LoRA settings must be positive")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.rank = int(rank)
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)
        self.lora_alpha = float(lora_alpha)
        self.semantic_features_preencoded_by_mtu3d = True

        # A and B are shared by query and semantic tokens.  B starts at zero,
        # so the frozen common MTU3D space is preserved exactly at init.
        self.semantic_lora_a = nn.Linear(hidden_size, rank, bias=False)
        self.semantic_lora_b = nn.Linear(rank, hidden_size, bias=False)
        nn.init.kaiming_uniform_(self.semantic_lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.semantic_lora_b.weight)

        # The only PTv3 path is a low-rank bilinear compatibility.  Relative
        # geometry and quality affect token reliability, not an unrestricted
        # candidate-level MLP.
        self.geometry_query = nn.Linear(hidden_size, rank, bias=False)
        self.geometry_point = nn.Linear(point_feature_dim, rank, bias=False)
        self.point_norm = nn.LayerNorm(point_feature_dim, elementwise_affine=False)
        self.relative_reliability = nn.Linear(4 + shell_count, 1, bias=False)
        self.quality_reliability = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.relative_reliability.weight)
        nn.init.zeros_(self.quality_reliability.weight)

        # Positive scales keep the score meaning stable across seeds.  The
        # final zero gate still makes the public model exactly baseline at init.
        self.semantic_scale_raw = nn.Parameter(torch.zeros(()))
        self.geometry_scale_raw = nn.Parameter(torch.full((), -1.0))
        self.interaction_scale_raw = nn.Parameter(torch.full((), -1.5))
        self.ground_scale_raw = nn.Parameter(torch.zeros(()))
        self.decision_scale_raw = nn.Parameter(torch.zeros(()))
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @property
    def fusion(self) -> "CandidateLocalPTV3LowRankCompatibilityResidual":
        return self

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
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

    @staticmethod
    def _masked_candidate_summary(
        score: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        valid = valid.bool()
        mean = (score * valid.to(score.dtype)).sum(dim=-1) / valid.sum(
            dim=-1
        ).clamp_min(1).to(score.dtype)
        maximum = score.masked_fill(~valid, torch.finfo(score.dtype).min).amax(dim=-1)
        maximum = torch.where(valid.any(dim=-1), maximum, torch.zeros_like(maximum))
        return 0.5 * (mean + maximum)

    @staticmethod
    def _masked_class_summary(
        score: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        valid = valid.bool()
        mean = (score * valid.to(score.dtype)).sum(dim=-1) / valid.sum(
            dim=-1
        ).clamp_min(1).to(score.dtype)
        maximum = score.masked_fill(~valid, torch.finfo(score.dtype).min).amax(dim=-1)
        maximum = torch.where(valid.any(dim=-1), maximum, torch.zeros_like(maximum))
        return 0.5 * (mean + maximum)

    def _shared_semantic_metric(self, value: torch.Tensor) -> torch.Tensor:
        clean = F.normalize(torch.nan_to_num(value), dim=-1, eps=1.0e-6)
        delta = self.semantic_lora_b(self.semantic_lora_a(clean))
        adapted = clean + (self.lora_alpha / self.rank) * delta
        return F.normalize(adapted, dim=-1, eps=1.0e-6)

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
        *,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "local_semantic_features",
            "local_semantic_mask",
            "query_locs",
            "query_valid",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"v30 candidate compatibility lacks fields: {missing}")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v30 gate mode: {gate_mode}")

        features = point_memory["local_backbone_features"]
        point_locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        shell_index = point_memory["local_shell_index"].long()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        if query.ndim != 3 or features.ndim != 4:
            raise ValueError("v30 expects query [B,Q,C] and point features [B,Q,K,D]")
        if query.shape[:2] != features.shape[:2] or query.shape[-1] != self.hidden_size:
            raise ValueError("v30 query/candidate dimensions do not match")
        if features.shape[-1] != self.point_feature_dim:
            raise ValueError("v30 PTv3 feature dimension does not match")
        if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
            raise ValueError("v30 semantic feature dimension does not match")
        if point_locs.shape != (*features.shape[:3], 3):
            raise ValueError("v30 local point locations must be [B,Q,K,3]")
        if distance.shape != features.shape[:3]:
            raise ValueError("v30 local point distances do not match")
        if point_valid.shape != features.shape[:3] or semantic_valid.shape != point_valid.shape:
            raise ValueError("v30 point/semantic masks do not match")
        if shell_index.shape != point_valid.shape or query_valid.shape != query.shape[:2]:
            raise ValueError("v30 shell/query masks do not match")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("v30 query locations must be [B,Q,>=3]")
        if real_object_mask.shape != query_valid.shape:
            raise ValueError("v30 real-object mask does not match candidates")

        parameter_dtype = self.geometry_query.weight.dtype
        frozen_query = query.detach().to(parameter_dtype)
        token_valid = point_valid & semantic_valid & query_valid.unsqueeze(-1)
        active = query_valid & token_valid.any(dim=-1)

        query_semantic = self._shared_semantic_metric(frozen_query)
        token_semantic = self._shared_semantic_metric(semantic.to(parameter_dtype))
        semantic_score = (
            query_semantic.unsqueeze(-2) * token_semantic
        ).sum(dim=-1)

        query_geometry = F.normalize(
            self.geometry_query(frozen_query), dim=-1, eps=1.0e-6
        )
        point_geometry = F.normalize(
            self.geometry_point(self.point_norm(torch.nan_to_num(features).to(parameter_dtype))),
            dim=-1,
            eps=1.0e-6,
        )
        geometry_score = (query_geometry.unsqueeze(-2) * point_geometry).sum(dim=-1)

        clean_locs = torch.nan_to_num(point_locs).to(parameter_dtype)
        clean_query_locs = torch.nan_to_num(query_locs[..., :3]).to(parameter_dtype)
        clean_distance = torch.nan_to_num(distance).to(parameter_dtype)
        relative_xyz = (
            clean_locs - clean_query_locs.unsqueeze(-2)
        ) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell_index.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(parameter_dtype)
        relative = torch.cat((relative_xyz, relative_distance, shell_one_hot), dim=-1)
        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp_min(0.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(token_valid.any()):
            age = age / age[token_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observation_count, age), dim=-1)
        reliability = torch.sigmoid(
            self.relative_reliability(relative).squeeze(-1)
            + self.quality_reliability(quality).squeeze(-1)
        )

        semantic_scale = F.softplus(self.semantic_scale_raw)
        geometry_scale = F.softplus(self.geometry_scale_raw)
        interaction_scale = F.softplus(self.interaction_scale_raw)
        token_score = reliability * (
            semantic_scale * semantic_score
            + geometry_scale * geometry_score
            + interaction_scale * semantic_score * geometry_score
        )
        token_score = token_score * token_valid.to(token_score.dtype)
        candidate_score = self._masked_candidate_summary(token_score, token_valid)
        candidate_score = candidate_score * active.to(candidate_score.dtype)

        ground_raw = F.softplus(self.ground_scale_raw) * candidate_score
        object_active = active & real_object_mask.bool()
        frontier_active = active & ~real_object_mask.bool()
        frontier_score = self._masked_class_summary(candidate_score, frontier_active)
        object_score = self._masked_class_summary(candidate_score, object_active)
        decision_raw = F.softplus(self.decision_scale_raw) * torch.stack(
            (frontier_score, object_score), dim=-1
        )
        decision_raw = decision_raw * active.any(dim=-1, keepdim=True).to(
            decision_raw.dtype
        )

        if gate_mode == "raw":
            gate = ground_raw.new_ones(())
        elif gate_mode == "off":
            gate = ground_raw.new_zeros(())
        else:
            gate = self.public_gate().to(ground_raw.dtype)
        return {
            "ground_delta": gate * ground_raw,
            "decision_delta": gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "active": active,
            "gate": gate,
        }

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                "shared_low_rank_semantic_geometry_compatibility_v30"
            ),
            "fusion_site": "after_frozen_mtu3d_ground_and_decision_heads",
            "query_source": "frozen_mtu3d_final_goal_conditioned_candidate_queries",
            "point_feature_dim": self.point_feature_dim,
            "hidden_size": self.hidden_size,
            "semantic_feature_dim": self.semantic_feature_dim,
            "compatibility_rank": self.rank,
            "lora_alpha": self.lora_alpha,
            "shared_query_semantic_lora": True,
            "ptv3_low_rank_bilinear_compatibility": True,
            "fixed_candidate_masked_mean_max_pool": True,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "ground_residual_is_candidate_local": True,
            "query_goal_only_residual_path": False,
            "zero_gate_exact_frozen_baseline": True,
            "empty_evidence_exact_frozen_baseline": True,
            "same_source_rgb_segment_semantics": True,
            "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": True,
            "semantic_lifting_uses_goal_coordinates": False,
            "semantic_lifting_uses_teacher_labels": False,
            "public_gate": float(self.public_gate().detach().cpu()),
        }


class CandidateLocalPTV3CausalCrossAttentionResidual(nn.Module):
    """Low-rank candidate-local token attention for v31.

    Unlike v30's fixed mean/max summaries, the frozen MTU3D candidate query
    selects relevant tokens inside only its own metric neighbourhood.  Every
    projection is bias-free and no query-only branch exists, so empty evidence
    is exactly the shared frozen/task-adapted MTU3D baseline.
    """

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        semantic_feature_dim: int,
        rank: int = 64,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
    ) -> None:
        super().__init__()
        if semantic_feature_dim != hidden_size:
            raise ValueError("v31 requires frozen MTU3D-aligned semantic features")
        if rank < 4 or rank > min(point_feature_dim, hidden_size):
            raise ValueError("v31 attention rank is invalid")
        self.point_feature_dim = int(point_feature_dim)
        self.hidden_size = int(hidden_size)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.rank = int(rank)
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)
        self.semantic_features_preencoded_by_mtu3d = True

        self.query_projector = nn.Linear(hidden_size, rank, bias=False)
        self.point_projector = nn.Linear(point_feature_dim, rank, bias=False)
        self.semantic_projector = nn.Linear(hidden_size, rank, bias=False)
        self.relative_projector = nn.Linear(4 + shell_count, rank, bias=False)
        self.quality_projector = nn.Linear(3, rank, bias=False)
        self.point_norm = nn.LayerNorm(point_feature_dim, elementwise_affine=False)
        self.semantic_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.key_norm = nn.LayerNorm(rank, elementwise_affine=False)
        self.value_projector = nn.Linear(rank, rank, bias=False)
        self.ground_scale_raw = nn.Parameter(torch.zeros(()))
        self.decision_scale_raw = nn.Parameter(torch.zeros(()))
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @property
    def fusion(self) -> "CandidateLocalPTV3CausalCrossAttentionResidual":
        return self

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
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

    @staticmethod
    def _masked_class_summary(score: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        valid = valid.bool()
        mean = (score * valid.to(score.dtype)).sum(-1) / valid.sum(-1).clamp_min(1).to(score.dtype)
        maximum = score.masked_fill(~valid, torch.finfo(score.dtype).min).amax(-1)
        return torch.where(valid.any(-1), 0.5 * (mean + maximum), torch.zeros_like(mean))

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
        *,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "local_semantic_features",
            "local_semantic_mask",
            "query_locs",
            "query_valid",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"v31 candidate attention lacks fields: {missing}")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v31 gate mode: {gate_mode}")
        features = point_memory["local_backbone_features"]
        locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        shell = point_memory["local_shell_index"].long()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        if query.ndim != 3 or features.ndim != 4 or query.shape[:2] != features.shape[:2]:
            raise ValueError("v31 query/local-token candidate dimensions do not match")
        if query.shape[-1] != self.hidden_size or features.shape[-1] != self.point_feature_dim:
            raise ValueError("v31 frozen feature dimensions do not match")
        if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
            raise ValueError("v31 semantic feature dimensions do not match")
        if locs.shape != (*features.shape[:3], 3) or distance.shape != features.shape[:3]:
            raise ValueError("v31 point geometry dimensions do not match")
        if point_valid.shape != features.shape[:3] or semantic_valid.shape != point_valid.shape:
            raise ValueError("v31 evidence masks do not match")
        if shell.shape != point_valid.shape or query_valid.shape != query.shape[:2]:
            raise ValueError("v31 shell/query masks do not match")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("v31 query locations do not match")
        if real_object_mask.shape != query_valid.shape:
            raise ValueError("v31 real-object mask does not match")

        parameter_dtype = self.query_projector.weight.dtype
        token_valid = point_valid & semantic_valid & query_valid.unsqueeze(-1)
        active = query_valid & token_valid.any(-1)
        frozen_query = torch.nan_to_num(query.detach()).to(parameter_dtype)
        q = F.normalize(self.query_projector(frozen_query), dim=-1, eps=1.0e-6)
        point = self.point_projector(
            self.point_norm(torch.nan_to_num(features).to(parameter_dtype))
        )
        semantic_key = self.semantic_projector(
            self.semantic_norm(torch.nan_to_num(semantic).to(parameter_dtype))
        )
        clean_locs = torch.nan_to_num(locs).to(parameter_dtype)
        clean_query_locs = torch.nan_to_num(query_locs[..., :3]).to(parameter_dtype)
        clean_distance = torch.nan_to_num(distance).to(parameter_dtype)
        relative_xyz = (clean_locs - clean_query_locs.unsqueeze(-2)) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell.clamp(min=0, max=self.shell_count - 1), num_classes=self.shell_count
        ).to(parameter_dtype)
        relative = torch.cat((relative_xyz, relative_distance, shell_one_hot), -1)
        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp_min(0.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(token_valid.any()):
            age = age / age[token_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observation_count, age), -1)
        key = self.key_norm(
            point
            + semantic_key
            + self.relative_projector(relative)
            + self.quality_projector(quality)
        )
        key = key * token_valid.unsqueeze(-1).to(key.dtype)
        attention_logits = (q.unsqueeze(-2) * key).sum(-1) / (self.rank**0.5)
        attention_logits = attention_logits.masked_fill(
            ~token_valid, torch.finfo(attention_logits.dtype).min
        )
        attention = torch.softmax(attention_logits, dim=-1)
        attention = torch.where(
            active.unsqueeze(-1), attention, torch.zeros_like(attention)
        )
        # Geometry, quality, and lifted RGB semantics may tell the frozen
        # MTU3D query *which* PTv3 token to read, but they must not be able to
        # manufacture a navigation residual without a PTv3 token.  Using the
        # conditioned key as the value made ``ptv3_backbone_zero`` retain a
        # useful residual and therefore did not identify a PTv3 contribution.
        # The bias-free point path below makes a zero PTv3 backbone collapse
        # exactly to the shared frozen MTU3D baseline, even with all masks and
        # auxiliary conditioning left intact.
        value = self.value_projector(point)
        value = value * token_valid.unsqueeze(-1).to(value.dtype)
        attended = (attention.unsqueeze(-1) * value).sum(-2)
        candidate_score = (q * attended).sum(-1) / (self.rank**0.5)
        candidate_score = candidate_score * active.to(candidate_score.dtype)

        ground_raw = F.softplus(self.ground_scale_raw) * candidate_score
        real = active & real_object_mask.bool()
        frontier = active & ~real_object_mask.bool()
        decision_raw = F.softplus(self.decision_scale_raw) * torch.stack(
            (
                self._masked_class_summary(candidate_score, frontier),
                self._masked_class_summary(candidate_score, real),
            ),
            dim=-1,
        )
        decision_raw = decision_raw * active.any(-1, keepdim=True).to(decision_raw.dtype)
        if gate_mode == "raw":
            gate = ground_raw.new_ones(())
        elif gate_mode == "off":
            gate = ground_raw.new_zeros(())
        else:
            gate = self.public_gate().to(ground_raw.dtype)
        return {
            "ground_delta": gate * ground_raw,
            "decision_delta": gate * decision_raw,
            "raw_ground_delta": ground_raw,
            "raw_decision_delta": decision_raw,
            "active": active,
            "gate": gate,
        }

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                "low_rank_causal_cross_attention_v31"
            ),
            "fusion_site": "after_shared_mtu3d_task_ground_and_decision_heads",
            "query_source": "frozen_mtu3d_final_goal_conditioned_candidate_queries",
            "point_feature_dim": self.point_feature_dim,
            "hidden_size": self.hidden_size,
            "semantic_feature_dim": self.semantic_feature_dim,
            "attention_rank": self.rank,
            "candidate_local_token_attention": True,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "ground_residual_is_candidate_local": True,
            "attention_value_source": "frozen_ptv3_backbone_only",
            "auxiliary_conditioning_can_generate_value_without_ptv3": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "query_goal_only_residual_path": False,
            "zero_gate_exact_frozen_baseline": True,
            "empty_evidence_exact_frozen_baseline": True,
            "same_source_rgb_segment_semantics": True,
            "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": True,
            "relative_xyz_directly_affects_attention": True,
            "semantic_lifting_uses_goal_coordinates": False,
            "semantic_lifting_uses_teacher_labels": False,
            "public_gate": float(self.public_gate().detach().cpu()),
        }


class CandidateLocalPTV3FinalQueryLoRA(nn.Module):
    """Candidate-local PTv3 LoRA update of MTU3D's final query representation.

    V31 applied a scalar residual after the frozen task heads and could lower
    cross entropy with a scene-generic point prior. This adapter instead
    updates the final prompt-conditioned candidate tokens and lets the
    original frozen MTU3D grounding/decision heads consume them. Q/K/V/O are
    initialized from the last MTU3D visual cross-attention and receive only
    rank-r LoRA deltas. The value path is bias-free and depends exclusively
    on frozen PTv3 features; semantics, relative geometry, and reconstruction
    quality may only select or multiplicatively weight that PTv3 value.
    """

    def __init__(
        self,
        source_cross_attention: nn.Module,
        *,
        point_feature_dim: int,
        semantic_feature_dim: int,
        lora_rank: int = 8,
        point_rank: int = 64,
        semantic_rank: int = 32,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
        lora_alpha: float = 8.0,
        expose_point_auxiliary: bool = False,
    ) -> None:
        super().__init__()
        source = source_cross_attention.multihead_attn
        if source.in_proj_weight is None:
            raise ValueError("v41 requires combined frozen MTU3D Q/K/V weights")
        self.hidden_size = int(source.embed_dim)
        self.num_heads = int(source.num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.point_feature_dim = int(point_feature_dim)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.lora_rank = int(lora_rank)
        self.point_rank = int(point_rank)
        self.semantic_rank = int(semantic_rank)
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)
        self.lora_scale = float(lora_alpha) / float(lora_rank)
        self.expose_point_auxiliary = bool(expose_point_auxiliary)
        self.semantic_features_preencoded_by_mtu3d = True
        if self.hidden_size % self.num_heads:
            raise ValueError("v41 hidden size must be divisible by attention heads")
        if min(lora_rank, point_rank, semantic_rank, shell_count) < 1:
            raise ValueError("v41 ranks and shell count must be positive")
        if lora_rank > self.hidden_size or coordinate_scale_m <= 0:
            raise ValueError("v41 LoRA rank/coordinate scale is invalid")
        if semantic_feature_dim != self.hidden_size:
            raise ValueError("v41 requires frozen MTU3D-aligned semantics")

        qkv_weight = source.in_proj_weight.detach().chunk(3, dim=0)
        qkv_bias = (
            (None, None, None)
            if source.in_proj_bias is None
            else source.in_proj_bias.detach().chunk(3, dim=0)
        )
        for name, value in zip(("q", "k", "v"), qkv_weight):
            self.register_buffer(f"base_{name}_weight", value.clone(), persistent=True)
        for name, value in zip(("q", "k", "v"), qkv_bias):
            self.register_buffer(
                f"base_{name}_bias",
                None if value is None else value.clone(),
                persistent=True,
            )
        self.register_buffer(
            "base_o_weight", source.out_proj.weight.detach().clone(), persistent=True
        )
        self.register_buffer(
            "base_norm_weight",
            source_cross_attention.norm.weight.detach().clone(),
            persistent=True,
        )
        self.register_buffer(
            "base_norm_bias",
            source_cross_attention.norm.bias.detach().clone(),
            persistent=True,
        )
        self.norm_eps = float(source_cross_attention.norm.eps)

        for projection in ("q", "k", "v", "o"):
            down = nn.Parameter(torch.empty(self.lora_rank, self.hidden_size))
            up = nn.Parameter(torch.zeros(self.hidden_size, self.lora_rank))
            nn.init.kaiming_uniform_(down, a=math.sqrt(5.0))
            setattr(self, f"lora_{projection}_down", down)
            setattr(self, f"lora_{projection}_up", up)

        # A compact bias-free bridge is less prone to memorize ~1k decisions
        # than a dense 1088x768 projector. A small non-zero output init gives
        # the ungated raw branch an immediately testable point signal.
        self.point_norm = nn.LayerNorm(
            self.point_feature_dim, elementwise_affine=False
        )
        self.point_down = nn.Linear(
            self.point_feature_dim, self.point_rank, bias=False
        )
        self.point_up = nn.Linear(self.point_rank, self.hidden_size, bias=False)
        nn.init.normal_(self.point_up.weight, mean=0.0, std=0.002)

        relative_dim = 4 + self.shell_count
        self.relative_key = nn.Linear(relative_dim, self.hidden_size, bias=False)
        self.quality_key = nn.Linear(3, self.hidden_size, bias=False)
        self.semantic_query = nn.Linear(
            self.hidden_size, self.semantic_rank, bias=False
        )
        self.semantic_token = nn.Linear(
            self.semantic_feature_dim, self.semantic_rank, bias=False
        )
        self.relative_relevance = nn.Linear(relative_dim, 1, bias=False)
        self.quality_relevance = nn.Linear(3, 1, bias=False)
        self.semantic_scale_raw = nn.Parameter(torch.tensor(-1.0))
        # softplus(3.98) is about four: selection is not initialized as v31's
        # almost-uniform normalized-dot-product attention.
        self.semantic_temperature_raw = nn.Parameter(torch.tensor(3.98))
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @property
    def fusion(self) -> "CandidateLocalPTV3FinalQueryLoRA":
        return self

    def _weight(self, projection: str) -> torch.Tensor:
        base = getattr(self, f"base_{projection}_weight")
        down = getattr(self, f"lora_{projection}_down")
        up = getattr(self, f"lora_{projection}_up")
        return base + self.lora_scale * (up @ down)

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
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

    def forward(
        self,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
        *,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        del real_object_mask
        required = {
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_point_mask",
            "local_shell_index",
            "local_semantic_features",
            "local_semantic_mask",
            "query_locs",
            "query_valid",
        }
        missing = sorted(required.difference(point_memory))
        if missing:
            raise KeyError(f"v41 final-query LoRA lacks fields: {missing}")
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v41 gate mode: {gate_mode}")

        features = point_memory["local_backbone_features"]
        locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell = point_memory["local_shell_index"].long()
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        if query.ndim != 3 or features.ndim != 4 or query.shape[:2] != features.shape[:2]:
            raise ValueError("v41 query/local-token candidate dimensions do not match")
        if query.shape[-1] != self.hidden_size or features.shape[-1] != self.point_feature_dim:
            raise ValueError("v41 frozen feature dimensions do not match")
        if semantic.shape != (*features.shape[:3], self.semantic_feature_dim):
            raise ValueError("v41 semantic feature dimensions do not match")
        if locs.shape != (*features.shape[:3], 3) or distance.shape != features.shape[:3]:
            raise ValueError("v41 point geometry dimensions do not match")
        if point_valid.shape != features.shape[:3] or semantic_valid.shape != point_valid.shape:
            raise ValueError("v41 point/semantic masks do not match")
        if shell.shape != point_valid.shape or query_valid.shape != query.shape[:2]:
            raise ValueError("v41 shell/query masks do not match")
        if query_locs.shape[:2] != query.shape[:2] or query_locs.shape[-1] < 3:
            raise ValueError("v41 query locations do not match")

        dtype = self.point_down.weight.dtype
        token_valid = point_valid & semantic_valid & query_valid.unsqueeze(-1)
        active = query_valid & token_valid.any(dim=-1)
        frozen_query = torch.nan_to_num(query.detach()).to(dtype)
        clean_features = self.point_norm(torch.nan_to_num(features).to(dtype))
        point_hidden = self.point_up(F.gelu(self.point_down(clean_features)))
        point_hidden = point_hidden * token_valid.unsqueeze(-1).to(dtype)
        clean_semantic = torch.nan_to_num(semantic).to(dtype)

        clean_locs = torch.nan_to_num(locs).to(dtype)
        clean_query_locs = torch.nan_to_num(query_locs[..., :3]).to(dtype)
        clean_distance = torch.nan_to_num(distance).to(dtype)
        relative_xyz = (
            clean_locs - clean_query_locs.unsqueeze(-2)
        ) / self.coordinate_scale_m
        relative_distance = clean_distance.unsqueeze(-1) / self.coordinate_scale_m
        shell_one_hot = F.one_hot(
            shell.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(dtype)
        relative = torch.cat((relative_xyz, relative_distance, shell_one_hot), -1)
        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp_min(0.0)
        observation_count = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(token_valid.any()):
            age = age / age[token_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observation_count, age), -1)

        semantic_q = F.normalize(
            self.semantic_query(frozen_query), dim=-1, eps=1.0e-6
        )
        semantic_k = F.normalize(
            self.semantic_token(clean_semantic), dim=-1, eps=1.0e-6
        )
        semantic_compatibility = (
            semantic_q.unsqueeze(-2) * semantic_k
        ).sum(dim=-1)
        temperature = F.softplus(self.semantic_temperature_raw)
        relevance_logit = (
            temperature * semantic_compatibility
            + self.relative_relevance(relative).squeeze(-1)
            + self.quality_relevance(quality).squeeze(-1)
        )
        relevance = torch.sigmoid(relevance_logit)
        relevance = relevance * token_valid.to(dtype)

        semantic_scale = F.softplus(self.semantic_scale_raw)
        key_input = (
            point_hidden
            + semantic_scale * clean_semantic
            + self.relative_key(relative)
            + self.quality_key(quality)
        )
        key_input = key_input * token_valid.unsqueeze(-1).to(dtype)
        q = F.linear(frozen_query, self._weight("q"), self.base_q_bias)
        k = F.linear(key_input, self._weight("k"), self.base_k_bias)
        # No frozen bias is allowed on the sole value source: PTv3=0 must
        # collapse exactly to zero even when semantic/geometry remain valid.
        v = F.linear(point_hidden, self._weight("v"), None)
        v = v * relevance.unsqueeze(-1)

        batch, candidates, local_tokens = token_valid.shape
        q = q.reshape(batch, candidates, self.num_heads, self.head_dim)
        k = k.reshape(
            batch, candidates, local_tokens, self.num_heads, self.head_dim
        )
        v = v.reshape_as(k)
        scores = (q.unsqueeze(-3) * k).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            ~token_valid.unsqueeze(-1), torch.finfo(scores.dtype).min
        )
        attention = torch.softmax(scores, dim=-2)
        attention = torch.where(
            active.unsqueeze(-1).unsqueeze(-1),
            attention,
            torch.zeros_like(attention),
        )
        context = (attention.unsqueeze(-1) * v).sum(dim=-3)
        context = context.reshape(batch, candidates, self.hidden_size)
        update = F.linear(context, self._weight("o"), None)

        normalized = F.layer_norm(
            frozen_query + update,
            (self.hidden_size,),
            self.base_norm_weight,
            self.base_norm_bias,
            self.norm_eps,
        )
        null_response = F.layer_norm(
            frozen_query,
            (self.hidden_size,),
            self.base_norm_weight,
            self.base_norm_bias,
            self.norm_eps,
        )
        raw_delta = (normalized - null_response) * active.unsqueeze(-1).to(dtype)
        if gate_mode == "raw":
            gate = raw_delta.new_ones(())
        elif gate_mode == "off":
            gate = raw_delta.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(dtype)
        return {
            "query_delta": (gate * raw_delta).to(query.dtype),
            "raw_query_delta": raw_delta.to(query.dtype),
            "active": active,
            "gate": gate,
            "mean_semantic_relevance": (
                relevance.sum() / token_valid.sum().clamp_min(1).to(dtype)
            ),
        }

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "candidate_local_ptv3_final_mtu3d_query_low_rank_lora_"
                "point_only_aux_v42"
                if self.expose_point_auxiliary
                else "candidate_local_ptv3_final_mtu3d_query_low_rank_lora_v41"
            ),
            "fusion_site": "after_frozen_mtu3d_layer4_before_original_task_heads",
            "query_source": "frozen_mtu3d_final_goal_conditioned_candidate_queries",
            "point_feature_dim": self.point_feature_dim,
            "hidden_size": self.hidden_size,
            "semantic_feature_dim": self.semantic_feature_dim,
            "attention_heads": self.num_heads,
            "lora_rank": self.lora_rank,
            "point_bridge_rank": self.point_rank,
            "semantic_relevance_rank": self.semantic_rank,
            "base_attention_source": "immutable_copy_of_mtu3d_layer4_mv_attention",
            "original_mtu3d_heads_consume_updated_query": True,
            "point_only_auxiliary_ranker": self.expose_point_auxiliary,
            "candidate_local_token_attention": True,
            "global_point_pool_used": False,
            "point_tokens_appended_to_mv": False,
            "attention_value_source": "frozen_ptv3_backbone_only_bias_free",
            "semantic_and_coordinate_condition_value_multiplicatively": True,
            "auxiliary_conditioning_can_generate_value_without_ptv3": False,
            "null_attention_response_subtracted": True,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "zero_gate_exact_frozen_baseline": True,
            "empty_evidence_exact_frozen_baseline": True,
            "same_source_rgb_segment_semantics": True,
            "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": True,
            "semantic_lifting_uses_goal_coordinates": False,
            "semantic_lifting_uses_teacher_labels": False,
            "public_gate": float(self.public_gate().detach().cpu()),
        }


class MTU3DPTV3CandidateLogitResidualSystem(nn.Module):
    """Frozen Sonata/PTv3 + frozen MTU3D + trainable direct residual head."""

    LOGIT_KEYS = ("ground_logits", "og3d_logits", "decision_logits")

    def __init__(
        self,
        point_encoder: PTV3TokenEncoder,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        hidden_size: int = 768,
        num_heads: int = 12,
        semantic_feature_dim: Optional[int] = None,
        semantic_features_preencoded_by_mtu3d: bool = False,
        compatibility_rank: Optional[int] = None,
        causal_cross_attention_rank: Optional[int] = None,
        final_query_lora_rank: Optional[int] = None,
        final_query_point_auxiliary: bool = False,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    ) -> None:
        super().__init__()
        if not bool(getattr(point_encoder, "retain_high_resolution_cache", False)):
            raise ValueError(
                "direct candidate residual requires a retained high-resolution PTv3 cache"
            )
        self.point_encoder = point_encoder
        self.navigation_model = navigation_model
        self.shells = tuple((float(a), float(b), int(k)) for a, b, k in shells)
        # Keep this public name compatible with strict checkpoint/training code.
        selected_adapters = sum(
            value is not None
            for value in (
                compatibility_rank,
                causal_cross_attention_rank,
                final_query_lora_rank,
            )
        )
        if selected_adapters > 1:
            raise ValueError("choose only one candidate-local adapter architecture")
        if final_query_point_auxiliary and final_query_lora_rank is None:
            raise ValueError("point-only auxiliary requires final-query LoRA")
        if final_query_lora_rank is not None:
            if not semantic_features_preencoded_by_mtu3d or semantic_feature_dim is None:
                raise ValueError("v41 requires frozen MTU3D-aligned semantics")
            layers = navigation_model.unified_encoder.unified_encoder
            memory = layers[-1].memory2ca
            source = memory["mv"] if "mv" in memory else None
            if source is None:
                raise ValueError("v41 requires MTU3D layer4 mv cross-attention")
            self.point_memory_adapter = CandidateLocalPTV3FinalQueryLoRA(
                source,
                point_feature_dim=point_feature_dim,
                semantic_feature_dim=semantic_feature_dim,
                lora_rank=int(final_query_lora_rank),
                shell_count=len(self.shells),
                expose_point_auxiliary=final_query_point_auxiliary,
            )
        elif causal_cross_attention_rank is not None:
            if final_query_point_auxiliary:
                raise ValueError("point-only auxiliary is available only for v42")
            if not semantic_features_preencoded_by_mtu3d or semantic_feature_dim is None:
                raise ValueError("v31 requires frozen MTU3D-aligned semantics")
            self.point_memory_adapter = CandidateLocalPTV3CausalCrossAttentionResidual(
                point_feature_dim=point_feature_dim,
                hidden_size=hidden_size,
                semantic_feature_dim=semantic_feature_dim,
                rank=int(causal_cross_attention_rank),
                shell_count=len(self.shells),
            )
        elif compatibility_rank is None:
            self.point_memory_adapter = CandidateLocalPTV3DirectLogitResidual(
                point_feature_dim=point_feature_dim,
                hidden_size=hidden_size,
                num_heads=num_heads,
                semantic_feature_dim=semantic_feature_dim,
                semantic_features_preencoded_by_mtu3d=(
                    semantic_features_preencoded_by_mtu3d
                ),
                shell_count=len(self.shells),
            )
        else:
            if not semantic_features_preencoded_by_mtu3d:
                raise ValueError("v30 requires frozen MTU3D-preencoded semantics")
            if semantic_feature_dim is None:
                raise ValueError("v30 requires same-source semantic features")
            self.point_memory_adapter = CandidateLocalPTV3LowRankCompatibilityResidual(
                point_feature_dim=point_feature_dim,
                hidden_size=hidden_size,
                semantic_feature_dim=semantic_feature_dim,
                rank=int(compatibility_rank),
                shell_count=len(self.shells),
            )
        self.logit_calibrator = FixedLogitCalibrator()

    def _align_local_semantics_with_frozen_mtu3d(
        self, local_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        if not self.point_memory_adapter.semantic_features_preencoded_by_mtu3d:
            return dict(local_memory)
        if "local_semantic_features" not in local_memory:
            raise KeyError("v29 requires same-source local semantic features")
        if not hasattr(self.navigation_model, "mv_encoder"):
            raise AttributeError("frozen MTU3D has no official mv_encoder")
        output = _clone_tensor_container(dict(local_memory))
        features = output["local_semantic_features"]
        mask = output.get("local_semantic_mask")
        if mask is None:
            mask = output["local_point_mask"].bool()
        else:
            mask = mask.bool() & output["local_point_mask"].bool()
        parameter = next(self.navigation_model.mv_encoder.parameters())
        with torch.no_grad():
            encoded = self.navigation_model.mv_encoder(
                torch.nan_to_num(features).to(
                    device=parameter.device, dtype=parameter.dtype
                )
            )
        output["local_semantic_features"] = encoded * mask.unsqueeze(-1).to(
            encoded.dtype
        )
        output["local_semantic_mask"] = mask
        output["local_semantic_feature_source"] = (
            "same_source_segment_feature_after_frozen_official_mtu3d_mv_encoder"
        )
        return output

    def _point_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        del gate_mode
        required = ("query_pad_masks", "ptv3_query_locs")
        missing = [key for key in required if key not in data_dict]
        if missing:
            raise KeyError(f"direct candidate residual requires MTU3D fields: {missing}")
        local = bind_highres_ptv3_to_candidates(
            point_cache,
            query_locs=data_dict["ptv3_query_locs"],
            query_valid=data_dict["query_pad_masks"].bool(),
            shells=self.shells,
        )
        local.update(
            {
                "query_locs": data_dict["ptv3_query_locs"],
                "query_valid": data_dict["query_pad_masks"].bool(),
            }
        )
        attach_same_source_segment_semantics(local, data_dict)
        return local

    def prepare_local_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        return self._point_memory(data_dict, point_cache, gate_mode=gate_mode)

    def _baseline_with_query(
        self,
        data_dict: Mapping[str, Any],
        baseline_output: Optional[Mapping[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        supplied = None if baseline_output is None else dict(baseline_output)
        if supplied is not None and "mtu3d_query_features" in supplied:
            return supplied
        with torch.no_grad():
            recomputed = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        if "mtu3d_query_features" not in recomputed:
            raise KeyError("frozen MTU3D did not expose final candidate query features")
        if supplied is None:
            return dict(recomputed)
        # The cache stores pre-decision logits; verify that recreating the
        # frozen query did not silently change the baseline checkpoint/path.
        for key in ("ground_logits", "decision_logits"):
            cached = supplied[key]
            fresh = recomputed[key]
            if not torch.allclose(cached, fresh, rtol=1.0e-5, atol=1.0e-5, equal_nan=True):
                raise RuntimeError(f"cached and recomputed frozen MTU3D {key} disagree")
        supplied["mtu3d_query_features"] = recomputed["mtu3d_query_features"]
        return supplied

    def _decorate(
        self,
        output: Dict[str, Any],
        local_memory: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        output.update(
            {
                "ptv3_fusion_scale": self.public_fusion_scale(),
                "ptv3_candidate_local_enabled": True,
                "ptv3_global_pool_used_for_fusion": False,
                "ptv3_local_shells_m": [list(shell) for shell in self.shells],
                "ptv3_local_has_evidence": local_memory["local_has_evidence"],
                "ptv3_local_shell_counts": local_memory["local_shell_counts"],
                "ptv3_candidate_memory_audit": self.point_memory_adapter.audit(),
                "ptv3_gate_mode": gate_mode,
                "ptv3_logit_calibration_enabled": False,
            }
        )
        return output

    def _residual_output(
        self,
        data_dict: Mapping[str, Any],
        local_memory: Mapping[str, Any],
        baseline: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        query = baseline["mtu3d_query_features"].detach()
        local_memory = self._align_local_semantics_with_frozen_mtu3d(
            local_memory
        )
        residual = self.point_memory_adapter(
            query,
            local_memory,
            real_object_mask=data_dict["real_obj_pad_masks"].bool(),
            gate_mode=gate_mode,
        )
        output = dict(baseline)
        if "query_delta" in residual:
            adapted_query = query + residual["query_delta"]
            output["ground_logits"] = self.navigation_model.ground_head(
                adapted_query, data_dict["query_pad_masks"]
            )
            output["og3d_logits"] = output["ground_logits"]
            output["decision_logits"] = self.navigation_model.decision_head(
                adapted_query, data_dict["query_pad_masks"]
            )
            valid_candidates = data_dict["query_pad_masks"].bool()
            output["ptv3_direct_ground_delta"] = torch.where(
                valid_candidates,
                output["ground_logits"] - baseline["ground_logits"],
                torch.zeros_like(output["ground_logits"]),
            )
            output["ptv3_direct_decision_delta"] = (
                output["decision_logits"] - baseline["decision_logits"]
            )
            output["ptv3_final_query_delta"] = residual["query_delta"]
            if self.point_memory_adapter.expose_point_auxiliary:
                output["ptv3_aux_ground_logits"] = self.navigation_model.ground_head(
                    residual["raw_query_delta"], data_dict["query_pad_masks"]
                )
        else:
            output["ground_logits"] = baseline["ground_logits"] + residual["ground_delta"]
            output["og3d_logits"] = output["ground_logits"]
            output["decision_logits"] = (
                baseline["decision_logits"] + residual["decision_delta"]
            )
            output["ptv3_direct_ground_delta"] = residual["ground_delta"]
            output["ptv3_direct_decision_delta"] = residual["decision_delta"]
        return self._decorate(output, local_memory, gate_mode=gate_mode)

    def forward_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        baseline = self._baseline_with_query(data_dict, baseline_output)
        raw = self._residual_output(
            data_dict, local_memory, baseline, gate_mode="raw"
        )
        public = self._residual_output(
            data_dict, local_memory, baseline, gate_mode="public"
        )
        for key in self.LOGIT_KEYS:
            public[f"ptv3_raw_{key}"] = raw[key]
        return public

    def forward_public_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        baseline = self._baseline_with_query(data_dict, baseline_output)
        return self._residual_output(
            data_dict, local_memory, baseline, gate_mode=gate_mode
        )

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        local = self._point_memory(data_dict, point_cache, gate_mode="public")
        return self.forward_from_local_memory(
            data_dict, local, baseline_output=baseline_output
        )

    def forward_public_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        local = self._point_memory(data_dict, point_cache, gate_mode=gate_mode)
        return self.forward_public_from_local_memory(
            data_dict,
            local,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )

    def public_fusion_scale(self) -> torch.Tensor:
        return self.point_memory_adapter.public_fusion_scale()
