"""Geometry-explicit successor to the candidate-local v107 ranker.

V107 can learn to ignore relative coordinates because geometry only enters
additively in attention keys and a sigmoid value gate.  V140 adds a strictly
multiplicative PTv3-feature x relative-geometry path and aggregates it inside
each audited metric shell before combining shells.  Geometry and semantics
still cannot create a score when the frozen PTv3 backbone value is zero.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_max_type_ranker_v107 import (
    CandidateLocalPTV3MaxTypeRankerV107,
)
from .ptv3_candidate_token_ranker_v43 import OBJECTNAV_CATEGORIES


V140_RBF_CENTERS: tuple[float, ...] = (
    0.05,
    0.15,
    0.30,
    0.50,
    0.75,
)


class CandidateLocalPTV3GeometricShellRankerV140(
    CandidateLocalPTV3MaxTypeRankerV107
):
    """Use explicit feature/geometry products and shell-wise attention."""

    def __init__(
        self,
        *,
        categories: Sequence[str] = OBJECTNAV_CATEGORIES,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        rank: int = 64,
        num_heads: int = 4,
        geometry_rank: int = 16,
    ) -> None:
        super().__init__(
            categories=categories,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            rank=rank,
            num_heads=num_heads,
        )
        if geometry_rank < 1:
            raise ValueError("v140 geometry rank must be positive")
        self.geometry_rank = int(geometry_rank)
        # xyz, |xyz|, xyz^2, sin(pi xyz), cos(pi xyz), d, d^2,
        # five fixed radial bases, and the three audited metric shells.
        self.geometry_basis_dim = 3 * 5 + 2 + len(V140_RBF_CENTERS) + self.shell_count
        self.geometry_point_down = nn.Linear(
            self.point_feature_dim, self.geometry_rank, bias=False
        )
        self.geometry_outer_out = nn.Linear(
            self.geometry_rank * self.geometry_basis_dim,
            self.rank,
            bias=False,
        )
        self.geometry_key = nn.Linear(
            self.geometry_basis_dim, self.rank, bias=False
        )
        self.geometry_shell_mix = nn.ModuleList(
            nn.Linear(self.rank, self.rank, bias=False)
            for _ in range(self.shell_count)
        )
        self.goal_shell_weight = nn.Linear(
            self.rank, self.shell_count, bias=False
        )
        self.geometry_attention_temperature_raw = nn.Parameter(torch.tensor(1.0))
        self.geometry_score_scale_raw = nn.Parameter(torch.tensor(0.0))

    def _geometry_basis(
        self,
        point_memory: Mapping[str, Any],
        *,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        locs = torch.nan_to_num(point_memory["local_point_locs"]).to(dtype)
        query_locs = torch.nan_to_num(point_memory["query_locs"][..., :3]).to(dtype)
        distance = torch.nan_to_num(point_memory["local_point_distance"]).to(dtype)
        shell = point_memory["local_shell_index"].long()
        point_valid = point_memory["local_point_mask"].bool()
        query_valid = point_memory["query_valid"].bool()
        relative_xyz = (
            locs - query_locs.unsqueeze(-2)
        ) / self.coordinate_scale_m
        normalized_distance = distance / self.coordinate_scale_m
        radial = torch.stack(
            [
                torch.exp(
                    -((normalized_distance - float(center)) / 0.12).square()
                )
                for center in V140_RBF_CENTERS
            ],
            dim=-1,
        )
        shell_one_hot = F.one_hot(
            shell.clamp(min=0, max=self.shell_count - 1),
            num_classes=self.shell_count,
        ).to(dtype)
        basis = torch.cat(
            (
                relative_xyz,
                relative_xyz.abs(),
                relative_xyz.square(),
                torch.sin(math.pi * relative_xyz),
                torch.cos(math.pi * relative_xyz),
                normalized_distance.unsqueeze(-1),
                normalized_distance.square().unsqueeze(-1),
                radial,
                shell_one_hot,
            ),
            dim=-1,
        )
        if basis.shape[-1] != self.geometry_basis_dim:
            raise RuntimeError("v140 geometry basis dimension drift")
        token_valid = point_valid & query_valid.unsqueeze(-1)
        basis = basis * token_valid.unsqueeze(-1).to(dtype)
        return basis, shell, token_valid

    def _geometric_context(
        self,
        point_memory: Mapping[str, Any],
        category_index: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = point_memory["local_backbone_features"]
        semantic = point_memory["local_semantic_features"]
        semantic_valid = point_memory["local_semantic_mask"].bool()
        batch, candidates, tokens, _ = features.shape
        dtype = self.geometry_point_down.weight.dtype
        basis, shell, token_valid = self._geometry_basis(
            point_memory, dtype=dtype
        )
        clean_features = self.point_norm(torch.nan_to_num(features).to(dtype))
        clean_semantic = self.semantic_norm(
            torch.nan_to_num(semantic).to(dtype)
        ) * semantic_valid.unsqueeze(-1).to(dtype)
        point_factor = self.geometry_point_down(clean_features)
        # This outer product is the only value source in the new path.  It is
        # exactly zero when the frozen PTv3 feature is zero, for every XYZ.
        outer = (
            point_factor.unsqueeze(-1) * basis.unsqueeze(-2)
        ).reshape(
            batch,
            candidates,
            tokens,
            self.geometry_rank * self.geometry_basis_dim,
        )
        value = self.geometry_outer_out(outer)
        key = (
            self.point_key(clean_features)
            + self.semantic_key(clean_semantic)
            + self.geometry_key(basis)
        ).reshape(
            batch,
            candidates,
            tokens,
            self.num_heads,
            self.head_dim,
        )
        value = value.reshape_as(key)
        query = self._goal_query(
            point_memory,
            category_index,
            batch=batch,
            device=features.device,
        )
        temperature = F.softplus(self.geometry_attention_temperature_raw)
        attention_logits = temperature * (
            query[:, None, None, :, :] * key
        ).sum(dim=-1) / math.sqrt(self.head_dim)

        shell_contexts = []
        shell_present = []
        for shell_index, mixer in enumerate(self.geometry_shell_mix):
            mask = token_valid & (shell == shell_index)
            present = mask.any(dim=-1)
            logits = attention_logits.masked_fill(
                ~mask.unsqueeze(-1), float("-inf")
            )
            attention = torch.softmax(logits, dim=2)
            attention = torch.where(
                present.unsqueeze(-1).unsqueeze(-1),
                attention,
                torch.zeros_like(attention),
            )
            context = (attention.unsqueeze(-1) * value).sum(dim=2).reshape(
                batch, candidates, self.rank
            )
            shell_contexts.append(mixer(context))
            shell_present.append(present)
        stacked = torch.stack(shell_contexts, dim=2)
        present = torch.stack(shell_present, dim=-1)
        goal_flat = query.reshape(batch, self.rank)
        shell_weight = torch.softmax(
            self.goal_shell_weight(goal_flat), dim=-1
        )[:, None, :]
        shell_weight = shell_weight * present.to(shell_weight.dtype)
        shell_weight = shell_weight / shell_weight.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0e-12)
        context = (stacked * shell_weight.unsqueeze(-1)).sum(dim=2)
        active = point_memory["query_valid"].bool() & present.any(dim=-1)
        context = context * active.unsqueeze(-1).to(context.dtype)
        return context, active, goal_flat

    def _candidate_score_residual(
        self,
        point_memory: Mapping[str, Any],
        *,
        context: torch.Tensor,
        raw_score: torch.Tensor,
        query_valid: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch, candidates, _ = context.shape
        category_index = point_memory.get("goal_category_index")
        if category_index is None:
            raise KeyError("v140 point memory lacks goal_category_index")
        geometry_context, geometry_active, goal = self._geometric_context(
            point_memory, category_index
        )
        if geometry_active.shape != active.shape:
            raise RuntimeError("v140 geometric active mask drift")
        geometry_scale = F.softplus(self.geometry_score_scale_raw)
        scaled_geometry_context = geometry_scale * geometry_context
        combined_context = context + scaled_geometry_context
        geometry_score = (
            goal[:, None, :] * scaled_geometry_context
        ).sum(dim=-1) / math.sqrt(self.rank)
        total_raw_score = raw_score + geometry_score

        candidate_type = self._candidate_types(
            point_memory,
            batch=batch,
            candidates=candidates,
            device=context.device,
        )
        auxiliary_candidate_score = self.type_context_score(
            combined_context
        ).squeeze(-1)
        auxiliary_type, present = self._aggregate(
            auxiliary_candidate_score, candidate_type, query_valid
        )
        goal_type, goal_present = self._aggregate(
            total_raw_score, candidate_type, query_valid
        )
        if not torch.equal(present, goal_present):
            raise RuntimeError("v140 type evidence topology drift")
        goal_scale = F.softplus(self.goal_type_scale_raw)
        type_logits = auxiliary_type + goal_scale * goal_type
        count = present.sum(dim=-1, keepdim=True).clamp_min(1).to(type_logits.dtype)
        center = (type_logits * present.to(type_logits.dtype)).sum(
            dim=-1, keepdim=True
        ) / count
        gathered = (type_logits - center).gather(1, candidate_type)
        type_scale = F.softplus(self.type_residual_scale_raw)
        type_residual = type_scale * gathered * active.to(gathered.dtype)
        return geometry_score + type_residual, {
            "candidate_context": combined_context,
            "geometric_candidate_context": geometry_context,
            "geometric_candidate_active": geometry_active,
            "geometry_score_residual": geometry_score,
            "geometry_score_scale": geometry_scale,
            "candidate_type_logits": type_logits.masked_fill(
                ~present, float("-inf")
            ),
            "candidate_type_present": present,
            "candidate_type_score_residual": type_residual,
            "candidate_type_residual_scale": type_scale,
            "goal_type_evidence_scale": goal_scale,
            "auxiliary_type_logits": auxiliary_type,
            "goal_score_type_logits": goal_type,
        }

    def forward(
        self,
        point_memory: Mapping[str, Any],
        category_index: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | Dict[str, torch.Tensor]:
        # Make the official category available to the polymorphic score hook
        # without changing v43/v107's public forward contract.
        memory = dict(point_memory)
        memory["goal_category_index"] = category_index
        return super().forward(
            memory, category_index, return_attention=return_attention
        )

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": (
                    "nav3r-candidate-local-ptv3-geometric-shell-ranker/v140"
                ),
                "architecture": (
                    "v107_plus_bias_free_ptv3_feature_x_relative_geometry_"
                    "outer_product_and_per_shell_goal_attention"
                ),
                "geometry_rank": self.geometry_rank,
                "geometry_basis_dim": self.geometry_basis_dim,
                "geometry_basis": [
                    "relative_xyz",
                    "absolute_relative_xyz",
                    "relative_xyz_squared",
                    "sin_pi_relative_xyz",
                    "cos_pi_relative_xyz",
                    "relative_distance",
                    "relative_distance_squared",
                    "five_fixed_radial_basis_functions",
                    "three_metric_shell_indicators",
                ],
                "feature_geometry_outer_product_before_pooling": True,
                "separate_attention_and_projection_per_metric_shell": True,
                "goal_conditioned_shell_combination": True,
                "geometric_context_exposed_to_future_query_bridge": True,
                "geometry_or_semantics_can_create_value_without_ptv3": False,
                "ptv3_backbone_zero_exact_zero_valid_logits": True,
                "goal_coordinates_used": False,
            }
        )
        return report
