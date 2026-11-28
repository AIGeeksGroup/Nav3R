"""Goal-conditioned token ranker for frozen candidate-local PTv3 features.

This module is the first stage of the v43 two-stage fusion protocol.  It is
deliberately independent of MTU3D logits: before attempting policy fusion we
require the frozen PTv3 tokens to rank synchronized candidates on held-out
scenes and to fail under matched wrong-cloud controls.

Geometry and same-source RGB semantics can select or multiplicatively gate a
PTv3 value, but they cannot create a score by themselves.  Consequently a
zero PTv3 backbone gives exactly zero logits for every valid candidate.  This
property makes the later causal claim identifiable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


OBJECTNAV_CATEGORIES: tuple[str, ...] = (
    "bed",
    "chair",
    "plant",
    "sofa",
    "toilet",
    "tv_monitor",
)


class CandidateLocalPTV3TokenRankerV43(nn.Module):
    """Rank candidates from all local PTv3 tokens and an official goal class."""

    def __init__(
        self,
        *,
        categories: Sequence[str] = OBJECTNAV_CATEGORIES,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        rank: int = 64,
        num_heads: int = 4,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        coordinate_scale_m: float = 3.0,
    ) -> None:
        super().__init__()
        self.categories = tuple(str(value) for value in categories)
        self.category_to_index = {
            name: index for index, name in enumerate(self.categories)
        }
        self.point_feature_dim = int(point_feature_dim)
        self.semantic_feature_dim = int(semantic_feature_dim)
        self.rank = int(rank)
        self.num_heads = int(num_heads)
        self.shell_count = int(shell_count)
        self.coordinate_scale_m = float(coordinate_scale_m)
        if len(self.categories) < 1 or len(self.category_to_index) != len(
            self.categories
        ):
            raise ValueError("v43 categories must be non-empty and unique")
        if min(self.point_feature_dim, self.semantic_feature_dim, self.rank) < 1:
            raise ValueError("v43 feature dimensions must be positive")
        if self.rank % self.num_heads or self.coordinate_scale_m <= 0:
            raise ValueError("v43 rank/heads or coordinate scale is invalid")
        if self.shell_count != len(DEFAULT_LOCAL_SHELLS):
            raise ValueError("v43 is predeclared for the three audited local shells")
        self.head_dim = self.rank // self.num_heads

        self.category_query = nn.Embedding(len(self.categories), self.rank)
        nn.init.normal_(self.category_query.weight, mean=0.0, std=0.02)
        self.point_norm = nn.LayerNorm(
            self.point_feature_dim, elementwise_affine=False
        )
        self.semantic_norm = nn.LayerNorm(
            self.semantic_feature_dim, elementwise_affine=False
        )
        self.point_key = nn.Linear(
            self.point_feature_dim, self.rank, bias=False
        )
        self.point_value = nn.Linear(
            self.point_feature_dim, self.rank, bias=False
        )
        self.semantic_key = nn.Linear(
            self.semantic_feature_dim, self.rank, bias=False
        )
        relative_dim = 4 + self.shell_count
        self.relative_key = nn.Linear(relative_dim, self.rank, bias=False)
        self.quality_key = nn.Linear(3, self.rank, bias=False)
        # These gates can suppress or retain a PTv3-derived value but cannot
        # manufacture one when the frozen PTv3 feature is zero.
        self.relative_value_gate = nn.Linear(
            relative_dim, self.rank, bias=False
        )
        self.semantic_value_gate = nn.Linear(
            self.semantic_feature_dim, self.rank, bias=False
        )
        self.quality_value_gate = nn.Linear(3, self.rank, bias=False)
        self.output_temperature_raw = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return reference.new_zeros(reference.shape)
        value = torch.as_tensor(
            value, device=reference.device, dtype=reference.dtype
        )
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(
                f"{key} must have shape {reference.shape}, got {value.shape}"
            )
        return torch.nan_to_num(value)

    def category_indices(
        self, categories: Sequence[str], *, device: torch.device
    ) -> torch.Tensor:
        missing = sorted(set(map(str, categories)) - set(self.category_to_index))
        if missing:
            raise ValueError(f"v43 unknown ObjectNav categories: {missing}")
        return torch.tensor(
            [self.category_to_index[str(value)] for value in categories],
            dtype=torch.long,
            device=device,
        )

    def _goal_query(
        self,
        point_memory: Mapping[str, Any],
        category_index: Any,
        *,
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return one multi-head goal query per batch row.

        This small override point lets the VLN-CE successor consume the
        already-frozen MTU3D prompt tokens while preserving the exact v43
        ObjectNav checkpoint/state contract.
        """

        category_index = torch.as_tensor(
            category_index, device=device, dtype=torch.long
        ).reshape(-1)
        if category_index.shape != (batch,):
            raise ValueError("v43 requires one official category index per batch row")
        if bool(
            ((category_index < 0) | (category_index >= len(self.categories))).any()
        ):
            raise ValueError("v43 category index is outside the official vocabulary")
        return self.category_query(category_index).reshape(
            batch, self.num_heads, self.head_dim
        )

    def _candidate_conditioning(
        self,
        point_memory: Mapping[str, Any],
        *,
        batch: int,
        candidates: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optional candidate metadata terms for successor rankers.

        V43 intentionally has none.  Both returned terms only enter attention
        keys or multiplicative value gates; they can never create a score when
        the frozen PTv3 value is zero.
        """

        shape = (batch, candidates, self.rank)
        return (
            torch.zeros(shape, dtype=dtype, device=device),
            torch.zeros(shape, dtype=dtype, device=device),
        )

    def _candidate_score_residual(
        self,
        point_memory: Mapping[str, Any],
        *,
        context: torch.Tensor,
        raw_score: torch.Tensor,
        query_valid: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return an optional PTv3-context-derived score residual."""

        return torch.zeros_like(raw_score), {}

    def forward(
        self,
        point_memory: Mapping[str, Any],
        category_index: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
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
            raise KeyError(f"v43 point ranker lacks fields: {missing}")

        features = point_memory["local_backbone_features"]
        locs = point_memory["local_point_locs"]
        distance = point_memory["local_point_distance"]
        point_valid = point_memory["local_point_mask"].bool()
        shell = point_memory["local_shell_index"].long()
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        query_locs = point_memory["query_locs"]
        query_valid = point_memory["query_valid"].bool()
        if features.ndim != 4:
            raise ValueError("v43 PTv3 features must be [batch,candidate,token,dim]")
        batch, candidates, tokens, feature_dim = features.shape
        if feature_dim != self.point_feature_dim:
            raise ValueError("v43 PTv3 feature dimension drift")
        if semantic.shape != (batch, candidates, tokens, self.semantic_feature_dim):
            raise ValueError("v43 semantic feature dimension drift")
        if locs.shape != (batch, candidates, tokens, 3):
            raise ValueError("v43 point coordinates do not align")
        if distance.shape != (batch, candidates, tokens):
            raise ValueError("v43 point distances do not align")
        if point_valid.shape != distance.shape or semantic_valid.shape != distance.shape:
            raise ValueError("v43 point/semantic masks do not align")
        if shell.shape != distance.shape or query_valid.shape != (batch, candidates):
            raise ValueError("v43 shell/query masks do not align")
        if query_locs.shape[:2] != (batch, candidates) or query_locs.shape[-1] < 3:
            raise ValueError("v43 query coordinates do not align")
        dtype = self.point_key.weight.dtype
        # PTv3 evidence is the primary value path.  A point must not disappear
        # merely because the same-source RGB segmenter did not assign a valid
        # semantic token: doing so makes sparse semantic coverage an implicit
        # prerequisite for using the reconstructed cloud and contradicts the
        # all-token causal audit.  Semantics are masked independently below and
        # can only modulate points for which they actually exist.
        token_valid = point_valid & query_valid.unsqueeze(-1)
        active = query_valid & token_valid.any(dim=-1)
        clean_features = self.point_norm(
            torch.nan_to_num(features).to(dtype)
        )
        clean_semantic = self.semantic_norm(
            torch.nan_to_num(semantic).to(dtype)
        ) * semantic_valid.unsqueeze(-1).to(dtype)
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
        relative = torch.cat(
            (relative_xyz, relative_distance, shell_one_hot), dim=-1
        )
        confidence = self._optional_scalar(
            point_memory, "local_confidence", clean_distance
        ).clamp_min(0.0)
        observations = torch.log1p(
            self._optional_scalar(
                point_memory, "local_observation_count", clean_distance
            ).clamp_min(0.0)
        )
        age = self._optional_scalar(point_memory, "local_age", clean_distance)
        if bool(token_valid.any()):
            age = age / age[token_valid].abs().amax().clamp_min(1.0)
        quality = torch.stack((confidence, observations, age), dim=-1)
        candidate_key, candidate_value_gate = self._candidate_conditioning(
            point_memory,
            batch=batch,
            candidates=candidates,
            dtype=dtype,
            device=features.device,
        )
        if candidate_key.shape != (batch, candidates, self.rank) or (
            candidate_value_gate.shape != candidate_key.shape
        ):
            raise ValueError("candidate conditioning terms do not align")

        query = self._goal_query(
            point_memory,
            category_index,
            batch=batch,
            device=features.device,
        )
        key = (
            self.point_key(clean_features)
            + self.semantic_key(clean_semantic)
            + self.relative_key(relative)
            + self.quality_key(quality)
            + candidate_key.unsqueeze(-2)
        ).reshape(batch, candidates, tokens, self.num_heads, self.head_dim)
        point_value = self.point_value(clean_features)
        value_gate = torch.sigmoid(
            self.relative_value_gate(relative)
            + self.semantic_value_gate(clean_semantic)
            + self.quality_value_gate(quality)
            + candidate_value_gate.unsqueeze(-2)
        )
        value = (point_value * value_gate).reshape_as(key)
        valid_float = token_valid.unsqueeze(-1).unsqueeze(-1).to(dtype)
        key = key * valid_float
        value = value * valid_float

        attention_logits = (
            query[:, None, None, :, :] * key
        ).sum(dim=-1) / math.sqrt(self.head_dim)
        attention_logits = attention_logits.masked_fill(
            ~token_valid.unsqueeze(-1), float("-inf")
        )
        attention = torch.softmax(attention_logits, dim=2)
        attention = torch.where(
            active.unsqueeze(-1).unsqueeze(-1),
            attention,
            torch.zeros_like(attention),
        )
        context = (attention.unsqueeze(-1) * value).sum(dim=2)
        score = (
            query[:, None, :, :] * context
        ).sum(dim=(-1, -2)) / math.sqrt(self.rank)
        flat_context = context.reshape(batch, candidates, self.rank)
        score_residual, score_extras = self._candidate_score_residual(
            point_memory,
            context=flat_context,
            raw_score=score,
            query_valid=query_valid,
            active=active,
        )
        if score_residual.shape != score.shape:
            raise ValueError("candidate score residual does not align")
        score = score + score_residual
        temperature = F.softplus(self.output_temperature_raw)
        score = temperature * score
        score = score.masked_fill(
            ~query_valid, float("-inf")
        )
        if not return_attention:
            return score
        return {
            "logits": score,
            "attention": attention,
            "candidate_context": flat_context,
            "active": active,
            "temperature": temperature,
            **score_extras,
        }

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": "nav3r-candidate-local-ptv3-token-ranker/v43",
            "categories": list(self.categories),
            "point_feature_dim": self.point_feature_dim,
            "semantic_feature_dim": self.semantic_feature_dim,
            "rank": self.rank,
            "attention_heads": self.num_heads,
            "candidate_local_token_attention": True,
            "all_local_ptv3_tokens_available_to_attention": True,
            "ptv3_token_validity_independent_of_semantic_coverage": True,
            "global_scene_pool_used": False,
            "per_candidate_mean_max_only": False,
            "score_value_source": "frozen_ptv3_backbone_only_bias_free",
            "semantic_and_geometry_can_select_or_gate_ptv3_value": True,
            "semantic_or_geometry_can_create_score_without_ptv3": False,
            "ptv3_backbone_zero_exact_zero_valid_logits": True,
            "goal_coordinates_used": False,
            "teacher_labels_used_only_for_supervised_training": True,
        }
