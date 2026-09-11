"""Dual-evidence ObjectNav hierarchy over frozen candidate-local PTv3 tokens."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn.functional as F

from .ptv3_candidate_token_ranker_v43 import OBJECTNAV_CATEGORIES
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


class CandidateLocalPTV3DualTypeRankerV106(CandidateLocalPTV3TypeRankerV66):
    """Combine independent PTv3 context evidence and exact goal-score evidence.

    The v66 auxiliary direction had strong wrong-scene separation but narrowly
    missed the absolute type threshold.  V104 crossed that threshold using the
    grounding score itself, but its wrong-scene separation was insufficient.
    V106 learns one non-negative mixing scale and requires both signals to be
    produced from the same frozen PTv3 candidate contexts.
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
        self.goal_type_scale_raw = torch.nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _aggregate(
        score: torch.Tensor,
        candidate_type: torch.Tensor,
        query_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = []
        present_values = []
        for type_index in range(2):
            mask = query_valid & (candidate_type == type_index)
            present = mask.any(dim=-1)
            count = mask.sum(dim=-1).clamp_min(1).to(score.dtype)
            value = torch.logsumexp(
                score.masked_fill(~mask, float("-inf")), dim=-1
            ) - torch.log(count)
            values.append(torch.where(present, value, torch.zeros_like(value)))
            present_values.append(present)
        return torch.stack(values, dim=-1), torch.stack(present_values, dim=-1)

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
        auxiliary_candidate_score = self.type_context_score(context).squeeze(-1)
        auxiliary_type, present = self._aggregate(
            auxiliary_candidate_score, candidate_type, query_valid
        )
        goal_type, goal_present = self._aggregate(
            raw_score, candidate_type, query_valid
        )
        if not torch.equal(present, goal_present):
            raise RuntimeError("v106 type evidence topology drift")
        goal_scale = F.softplus(self.goal_type_scale_raw)
        type_logits = auxiliary_type + goal_scale * goal_type
        count = present.sum(dim=-1, keepdim=True).clamp_min(1).to(type_logits.dtype)
        center = (type_logits * present.to(type_logits.dtype)).sum(
            dim=-1, keepdim=True
        ) / count
        gathered = (type_logits - center).gather(1, candidate_type)
        residual_scale = F.softplus(self.type_residual_scale_raw)
        residual = residual_scale * gathered * active.to(gathered.dtype)
        return residual, {
            "candidate_type_logits": type_logits.masked_fill(
                ~present, float("-inf")
            ),
            "candidate_type_present": present,
            "candidate_type_score_residual": residual,
            "candidate_type_residual_scale": residual_scale,
            "goal_type_evidence_scale": goal_scale,
            "auxiliary_type_logits": auxiliary_type,
            "goal_score_type_logits": goal_type,
        }

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": "nav3r-candidate-local-ptv3-dual-type-ranker/v106",
                "type_decision_score_source": (
                    "sum_of_independent_ptv3_context_and_exact_goal_ground_score"
                ),
                "dual_type_evidence": True,
                "goal_type_evidence_nonnegative_scale": True,
                "ptv3_backbone_zero_exact_zero_valid_logits": True,
            }
        )
        return report
