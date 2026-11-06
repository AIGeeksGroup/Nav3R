"""Goal-score-coupled hierarchical PTv3 ranker for ObjectNav.

V66 learned object/frontier logits from a second random linear direction over
the attended point context.  That made type correctness weakly correlated
with candidate grounding.  V104 derives the type logits from the exact
goal-conditioned candidate score used by grounding, aggregated within each
candidate class.  The hierarchy therefore optimizes the two factors of joint
accuracy from one consistent PTv3 evidence score.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn.functional as F

from .ptv3_candidate_token_ranker_v43 import OBJECTNAV_CATEGORIES
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


class CandidateLocalPTV3GoalTypeRankerV104(CandidateLocalPTV3TypeRankerV66):
    """Use the exact pre-residual goal score for object/frontier evidence."""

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
        # The v66 auxiliary context direction is intentionally removed.  V104
        # has exactly one goal-conditioned evidence score per candidate.
        del self.type_context_score

    def _candidate_score_residual(
        self,
        point_memory: Mapping[str, Any],
        *,
        context: torch.Tensor,
        raw_score: torch.Tensor,
        query_valid: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del context
        batch, candidates = raw_score.shape
        candidate_type = self._candidate_types(
            point_memory,
            batch=batch,
            candidates=candidates,
            device=raw_score.device,
        )
        type_scores = []
        type_present = []
        for type_index in range(2):
            mask = query_valid & (candidate_type == type_index)
            present = mask.any(dim=-1)
            masked = raw_score.masked_fill(~mask, float("-inf"))
            count = mask.sum(dim=-1).clamp_min(1).to(raw_score.dtype)
            score = torch.logsumexp(masked, dim=-1) - torch.log(count)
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
        gathered = (type_logits - type_center).gather(1, candidate_type)
        scale = F.softplus(self.type_residual_scale_raw)
        residual = scale * gathered * active.to(gathered.dtype)
        return residual, {
            "candidate_type_logits": type_logits.masked_fill(
                ~present_mask, float("-inf")
            ),
            "candidate_type_present": present_mask,
            "candidate_type_score_residual": residual,
            "candidate_type_residual_scale": scale,
        }

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": "nav3r-candidate-local-ptv3-goal-type-ranker/v104",
                "type_decision_score_source": (
                    "exact_goal_conditioned_pre_residual_candidate_ground_score"
                ),
                "separate_random_type_context_direction_used": False,
                "ground_and_type_evidence_score_shared": True,
                "type_candidate_aggregation": "log_mean_exp_cardinality_normalized",
                "ptv3_backbone_zero_exact_zero_valid_logits": True,
            }
        )
        return report
