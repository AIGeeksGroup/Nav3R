"""Hierarchical object/frontier ranker over frozen candidate-local PTv3 tokens."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ptv3_candidate_token_ranker_v43 import (
    CandidateLocalPTV3TokenRankerV43,
    OBJECTNAV_CATEGORIES,
)


class CandidateLocalPTV3TypeRankerV66(CandidateLocalPTV3TokenRankerV43):
    """Model ObjectNav's object-vs-frontier hierarchy without MTU3D logits.

    Candidate type is topology already produced by the shared MTU3D/FastSAM
    candidate generator.  It may select or gate a frozen PTv3 value, but no
    type embedding, coordinate, semantic token, or bias can generate a score
    after the PTv3 backbone is zeroed.
    """

    def __init__(
        self,
        *,
        categories: Sequence[str] = OBJECTNAV_CATEGORIES,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        rank: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__(
            categories=categories,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            rank=rank,
            num_heads=num_heads,
        )
        self.candidate_type_key = nn.Embedding(2, self.rank)
        self.candidate_type_value_gate = nn.Embedding(2, self.rank)
        nn.init.normal_(self.candidate_type_key.weight, mean=0.0, std=0.02)
        nn.init.normal_(
            self.candidate_type_value_gate.weight, mean=0.0, std=0.02
        )
        self.type_context_score = nn.Linear(self.rank, 1, bias=False)
        self.type_residual_scale_raw = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _candidate_types(
        point_memory: Mapping[str, Any],
        *,
        batch: int,
        candidates: int,
        device: torch.device,
    ) -> torch.Tensor:
        value = point_memory.get("candidate_is_object")
        if value is None:
            raise KeyError("v66 point memory lacks candidate_is_object")
        value = torch.as_tensor(value, device=device, dtype=torch.bool)
        if value.shape != (batch, candidates):
            raise ValueError("v66 candidate type mask does not align")
        return value.long()

    def _candidate_conditioning(
        self,
        point_memory: Mapping[str, Any],
        *,
        batch: int,
        candidates: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidate_type = self._candidate_types(
            point_memory,
            batch=batch,
            candidates=candidates,
            device=device,
        )
        return (
            self.candidate_type_key(candidate_type).to(dtype),
            self.candidate_type_value_gate(candidate_type).to(dtype),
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
        batch, candidates, _ = context.shape
        candidate_type = self._candidate_types(
            point_memory,
            batch=batch,
            candidates=candidates,
            device=context.device,
        )
        point_type_score = self.type_context_score(context).squeeze(-1)
        type_scores = []
        type_present = []
        for type_index in range(2):
            mask = (
                query_valid
                & (candidate_type == type_index)
            )
            present = mask.any(dim=-1)
            # ObjectNav asks whether *any* candidate contains strong target
            # evidence.  A plain mean dilutes one correct object among dozens
            # of FastSAM distractors.  Log-mean-exp is a smooth evidence-max
            # while subtracting log(count) prevents candidate-rich types from
            # winning by cardinality alone.  All-zero PTv3 contexts still map
            # exactly to a zero type score for every present type.
            masked_score = point_type_score.masked_fill(~mask, float("-inf"))
            count = mask.sum(dim=-1).clamp_min(1).to(point_type_score.dtype)
            score = torch.logsumexp(masked_score, dim=-1) - torch.log(count)
            score = torch.where(present, score, torch.zeros_like(score))
            type_scores.append(score)
            type_present.append(present)
        type_logits = torch.stack(type_scores, dim=-1)
        present_mask = torch.stack(type_present, dim=-1)
        type_center = (
            type_logits * present_mask.to(type_logits.dtype)
        ).sum(dim=-1, keepdim=True) / present_mask.sum(
            dim=-1, keepdim=True
        ).clamp_min(1).to(type_logits.dtype)
        centered = type_logits - type_center
        gathered = centered.gather(1, candidate_type)
        scale = F.softplus(self.type_residual_scale_raw)
        residual = scale * gathered * active.to(gathered.dtype)
        auditable_type_logits = type_logits.masked_fill(
            ~present_mask, float("-inf")
        )
        return residual, {
            "candidate_type_logits": auditable_type_logits,
            "candidate_type_present": present_mask,
            "candidate_type_score_residual": residual,
            "candidate_type_residual_scale": scale,
        }

    def audit(self) -> Dict[str, Any]:
        return {
            **super().audit(),
            "schema": "nav3r-candidate-local-ptv3-type-ranker/v66",
            "hierarchical_object_frontier_candidate_model": True,
            "candidate_type_source": (
                "shared_mtu3d_fastsam_candidate_topology_not_goal_coordinates"
            ),
            "candidate_type_enters_key_or_multiplicative_gate_only": True,
            "type_decision_derived_from_frozen_ptv3_candidate_context": True,
            "type_candidate_aggregation": "log_mean_exp_cardinality_normalized",
            "candidate_type_or_type_head_can_create_score_without_ptv3": False,
            "ptv3_backbone_zero_exact_zero_valid_logits": True,
        }
