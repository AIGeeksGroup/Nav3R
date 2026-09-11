"""Instruction-conditioned candidate ranker for frozen VLN-CE PTv3 tokens."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import torch
import torch.nn as nn

from .ptv3_candidate_token_ranker_v43 import CandidateLocalPTV3TokenRankerV43


class CandidateLocalPTV3InstructionTokenRankerV59(
    CandidateLocalPTV3TokenRankerV43
):
    """Use frozen MTU3D prompt tokens instead of an ObjectNav class lookup.

    The point-value path is inherited unchanged from v43 and therefore remains
    bias-free and exclusively PTv3-derived.  The instruction only selects and
    gates those values.  Prompt tokens are produced by the frozen, original
    MTU3D text encoder during cache capture and runtime; no second language
    model is introduced.
    """

    def __init__(
        self,
        *,
        goal_token_dim: int = 768,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        rank: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__(
            categories=("__unused_instruction__",),
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            rank=rank,
            num_heads=num_heads,
        )
        # Remove the unused category table from the trainable/state contract.
        self.category_query = None
        self.categories = tuple()
        self.category_to_index = {}
        self.goal_token_dim = int(goal_token_dim)
        if self.goal_token_dim < 1:
            raise ValueError("v59 goal token dimension must be positive")
        self.goal_norm = nn.LayerNorm(
            self.goal_token_dim, elementwise_affine=False
        )
        self.goal_projection = nn.Linear(
            self.goal_token_dim, self.rank, bias=False
        )

    def _goal_query(
        self,
        point_memory: Mapping[str, Any],
        goal: Any,
        *,
        batch: int,
        device: torch.device,
    ) -> torch.Tensor:
        if not isinstance(goal, Mapping):
            raise TypeError("v59 goal must contain frozen MTU3D prompt tokens")
        tokens = torch.as_tensor(goal.get("goal_tokens"), device=device)
        valid = torch.as_tensor(
            goal.get("goal_valid"), device=device, dtype=torch.bool
        )
        if (
            tokens.ndim != 3
            or tokens.shape[0] != batch
            or tokens.shape[2] != self.goal_token_dim
        ):
            raise ValueError("v59 goal tokens must be [batch,tokens,768]")
        if valid.shape != tokens.shape[:2]:
            raise ValueError("v59 goal token validity mask does not align")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("v59 every instruction requires a valid prompt token")
        dtype = self.goal_projection.weight.dtype
        clean = self.goal_norm(torch.nan_to_num(tokens).to(dtype))
        weights = valid.unsqueeze(-1).to(dtype)
        pooled = (clean * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.goal_projection(pooled).reshape(
            batch, self.num_heads, self.head_dim
        )

    def category_indices(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("v59 consumes frozen instruction tokens, not categories")

    def audit(self) -> Dict[str, Any]:
        value = super().audit()
        value.update(
            {
                "schema": "nav3r-candidate-local-ptv3-instruction-token-ranker/v59",
                "categories": [],
                "goal_conditioning": "masked_mean_frozen_mtu3d_prompt_tokens",
                "goal_token_dim": self.goal_token_dim,
                "second_language_model_used": False,
                "mtu3d_text_encoder_frozen": True,
                "instruction_can_select_or_gate_ptv3_value": True,
                "instruction_can_create_score_without_ptv3": False,
            }
        )
        return value
