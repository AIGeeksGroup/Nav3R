"""Presence-oriented max aggregation for the v106 dual PTv3 hierarchy."""

from __future__ import annotations

from typing import Any, Dict

import torch

from .ptv3_candidate_dual_type_ranker_v106 import (
    CandidateLocalPTV3DualTypeRankerV106,
)


class CandidateLocalPTV3MaxTypeRankerV107(CandidateLocalPTV3DualTypeRankerV106):
    """Treat ObjectNav type selection as existence of one strong candidate.

    A goal is considered observable when any object candidate is close to an
    official goal viewpoint.  Log-mean-exp divided by candidate count can
    dilute that sparse evidence.  V107 uses a strict within-type maximum for
    both PTv3 evidence directions while leaving the within-type ground scores
    and all causal controls unchanged.
    """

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
            value = score.masked_fill(~mask, float("-inf")).amax(dim=-1)
            values.append(torch.where(present, value, torch.zeros_like(value)))
            present_values.append(present)
        return torch.stack(values, dim=-1), torch.stack(present_values, dim=-1)

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "schema": "nav3r-candidate-local-ptv3-max-type-ranker/v107",
                "type_candidate_aggregation": "strict_within_type_max",
                "type_semantics": "presence_of_any_strong_goal_conditioned_candidate",
            }
        )
        return report
