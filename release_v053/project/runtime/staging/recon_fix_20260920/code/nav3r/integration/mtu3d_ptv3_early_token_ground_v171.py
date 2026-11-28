"""V171: early candidate PTv3 tokens with exact frozen decision preservation."""

from __future__ import annotations

from typing import Any, Dict, Mapping, MutableMapping, Optional

import torch

from .mtu3d_ptv3_early_token_srt_v170 import (
    MTU3DEarlyCandidateTokenSRTV170,
    MTU3DPTV3EarlyTokenSRTV170System,
    V170_LOCAL_SHELLS,
)


V171_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-early-token-ground-adapter/v171"


class MTU3DEarlyCandidateTokenGroundV171(MTU3DEarlyCandidateTokenSRTV170):
    """The same early SRT token path, explicitly scoped to candidate ranking."""

    def audit(self) -> Dict[str, Any]:
        output = super().audit()
        output.update(
            {
                "schema": V171_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_owned_highres_ptv3_tokens_inside_early_mtu3d_srt_"
                    "with_exact_frozen_decision_logits"
                ),
                "point_branch_scope": "ground_candidate_ranking_only",
                "decision_logits_source": (
                    "same_forward_frozen_mtu3d_plus_shared_task_baseline"
                ),
                "decision_logits_exact_baseline": True,
                "decision_loss_trains_point_branch": False,
            }
        )
        return output


class MTU3DPTV3EarlyTokenGroundV171System(MTU3DPTV3EarlyTokenSRTV170System):
    """Retain v170 early spatial reasoning but never rewrite object/frontier."""

    def __init__(
        self,
        point_encoder: torch.nn.Module,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shells=V170_LOCAL_SHELLS,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        # Replace only the trainable adapter; frozen source projections are
        # copied again from the exact same MTU3D SRT layers.
        self.point_memory_adapter = MTU3DEarlyCandidateTokenGroundV171(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=len(V170_LOCAL_SHELLS),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )

    @staticmethod
    def _restore_decision(
        output: Dict[str, Any],
        baseline_output: Optional[Mapping[str, torch.Tensor]],
    ) -> Dict[str, Any]:
        if baseline_output is None or not torch.is_tensor(
            baseline_output.get("decision_logits")
        ):
            raise RuntimeError("v171 requires the same-forward frozen baseline decision")
        baseline = baseline_output["decision_logits"]
        output["decision_logits"] = baseline
        if "ptv3_raw_decision_logits" in output:
            output["ptv3_raw_decision_logits"] = baseline
        output["ptv3_decision_logits_exact_baseline"] = True
        output["ptv3_point_branch_scope"] = "ground_candidate_ranking_only"
        return output

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        output = super().forward_from_point_cache(
            data_dict, point_cache, baseline_output=baseline_output
        )
        return self._restore_decision(output, baseline_output)

    def forward_public_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        output = super().forward_public_from_point_cache(
            data_dict,
            point_cache,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )
        return self._restore_decision(output, baseline_output)

    def forward_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        output = super().forward_from_local_memory(
            data_dict, local_memory, baseline_output=baseline_output
        )
        return self._restore_decision(output, baseline_output)

    def forward_public_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        output = super().forward_public_from_local_memory(
            data_dict,
            local_memory,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )
        return self._restore_decision(output, baseline_output)
