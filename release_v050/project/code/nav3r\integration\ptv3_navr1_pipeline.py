"""End-to-end neural bridge from PTv3 point inputs into Nav-R1."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
import torch.nn as nn

from .ptv3_token_encoder import PTV3TokenEncoder


class PTV3NavR1Pipeline(nn.Module):
    """Run PTv3 and feed its spatial tokens to both Nav-R1 output heads.

    The wrapped Nav-R1 policy must implement the optional ``point_tokens`` and
    ``point_token_mask`` arguments added by this integration.  Its action head is
    the fast/navigation output; when enabled, its reasoning head is the
    slow/understanding output.  The same scene tokens condition both paths.
    """

    def __init__(self, point_encoder: PTV3TokenEncoder, navr1_policy: nn.Module):
        super().__init__()
        self.point_encoder = point_encoder
        self.navr1_policy = navr1_policy

    def forward(
        self,
        *,
        ptv3_input: Mapping[str, torch.Tensor],
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        return_reasoning: bool = True,
    ) -> Dict[str, torch.Tensor]:
        point_output = self.point_encoder(ptv3_input)
        gated_point_tokens = (
            point_output["point_tokens"] * point_output["fusion_scale"]
        )
        nav_output = self.navr1_policy(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_mask=image_mask,
            point_clouds=None,
            point_tokens=gated_point_tokens,
            point_token_mask=point_output["point_token_mask"],
            return_reasoning=return_reasoning,
        )
        return {
            **nav_output,
            "point_tokens": gated_point_tokens,
            "point_token_mask": point_output["point_token_mask"],
            "point_token_locs": point_output["point_token_locs"],
            "encoded_point_count": point_output["encoded_point_count"],
            "hierarchy_levels_restored": point_output[
                "hierarchy_levels_restored"
            ],
            "backbone_feature_dim": point_output["backbone_feature_dim"],
            "fusion_scale": point_output["fusion_scale"],
        }
