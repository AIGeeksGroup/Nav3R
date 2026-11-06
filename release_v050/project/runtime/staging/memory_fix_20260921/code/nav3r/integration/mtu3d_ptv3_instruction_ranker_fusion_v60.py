"""Fuse a causally validated frozen v59 VLN point ranker into MTU3D."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_instruction_token_ranker_v59 import (
    CandidateLocalPTV3InstructionTokenRankerV59,
)


V60_ADAPTER_SCHEMA = "nav3r-candidate-local-ptv3-mtu3d-adapter/v60"
V60_EMBEDDED_RANKER_SCHEMA = "nav3r-v60-embedded-frozen-v59-ranker/v1"


def embed_frozen_v59_ranker(
    ranker: CandidateLocalPTV3InstructionTokenRankerV59,
    *,
    source_checkpoint_sha256: str,
) -> Dict[str, Any]:
    if not source_checkpoint_sha256:
        raise ValueError("v60 embedded ranker needs its source checkpoint hash")
    state = {
        name: value.detach().cpu().clone()
        for name, value in ranker.state_dict().items()
    }
    return {
        "schema": V60_EMBEDDED_RANKER_SCHEMA,
        "source_checkpoint_sha256": str(source_checkpoint_sha256),
        "state_dict_sha256": tensor_state_sha256(state),
        "state_dict": state,
        "goal_token_dim": int(ranker.goal_token_dim),
        "point_feature_dim": int(ranker.point_feature_dim),
        "semantic_feature_dim": int(ranker.semantic_feature_dim),
        "rank": int(ranker.rank),
        "heads": int(ranker.num_heads),
        "model_audit": ranker.audit(),
    }


def load_embedded_frozen_v59_ranker(
    payload: Mapping[str, Any],
) -> CandidateLocalPTV3InstructionTokenRankerV59:
    if payload.get("schema") != V60_EMBEDDED_RANKER_SCHEMA:
        raise ValueError("v60 embedded frozen ranker schema mismatch")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("v60 embedded frozen ranker has no state")
    if tensor_state_sha256(state) != payload.get("state_dict_sha256"):
        raise ValueError("v60 embedded frozen ranker tensor hash mismatch")
    if not str(payload.get("source_checkpoint_sha256", "")):
        raise ValueError("v60 embedded frozen ranker lacks source identity")
    ranker = CandidateLocalPTV3InstructionTokenRankerV59(
        goal_token_dim=int(payload["goal_token_dim"]),
        point_feature_dim=int(payload["point_feature_dim"]),
        semantic_feature_dim=int(payload["semantic_feature_dim"]),
        rank=int(payload["rank"]),
        num_heads=int(payload["heads"]),
    )
    ranker.load_state_dict(state, strict=True)
    ranker.eval()
    for parameter in ranker.parameters():
        parameter.requires_grad = False
    if ranker.audit() != payload.get("model_audit"):
        raise ValueError("v60 embedded frozen ranker architecture audit drift")
    return ranker


class PretrainedPTV3InstructionRankerQueryFusionV60(nn.Module):
    """Project frozen, instruction-selected PTv3 context into MTU3D once."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3InstructionTokenRankerV59,
        *,
        hidden_size: int = 768,
        bridge_rank: int = 32,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if min(hidden_size, bridge_rank) < 1:
            raise ValueError("v60 hidden size and bridge rank must be positive")
        if layer_index != 2:
            raise ValueError("v60 is predeclared only after MTU3D layer 3")
        if not ranker_checkpoint_sha256:
            raise ValueError("v60 requires the frozen v59 checkpoint identity")
        self.ranker = ranker
        self.hidden_size = int(hidden_size)
        self.bridge_rank = int(bridge_rank)
        self.layer_index = int(layer_index)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()
        self.context_norm = nn.LayerNorm(
            self.ranker.rank, elementwise_affine=False
        )
        self.bridge_down = nn.Linear(
            self.ranker.rank, self.bridge_rank, bias=False
        )
        self.bridge_up = nn.Linear(
            self.bridge_rank, self.hidden_size, bias=False
        )
        nn.init.normal_(self.bridge_up.weight, mean=0.0, std=0.002)
        self.gate_raw = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _confidence_quality(point_memory: Mapping[str, Any]) -> torch.Tensor:
        mask = point_memory["local_point_mask"].bool()
        active = point_memory["query_valid"].bool() & mask.any(dim=-1)
        confidence = point_memory.get("local_confidence")
        if confidence is None:
            confidence_value = mask.to(torch.float32)
        else:
            confidence_value = torch.nan_to_num(confidence.float())
            if confidence_value.ndim == mask.ndim + 1:
                confidence_value = confidence_value.squeeze(-1)
            if confidence_value.shape != mask.shape:
                raise ValueError("v60 confidence shape does not match local points")
            confidence_value = confidence_value.clamp(0.0, 1.0)
        mean_confidence = (
            confidence_value * mask.to(confidence_value.dtype)
        ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1).to(confidence_value.dtype)
        coverage = mask.float().mean(dim=-1).sqrt()
        return (
            (0.5 + 0.5 * mean_confidence)
            * coverage
            * active.to(coverage.dtype)
        )

    def train(
        self, mode: bool = True
    ) -> "PretrainedPTV3InstructionRankerQueryFusionV60":
        super().train(mode)
        self.ranker.eval()
        return self

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) != self.layer_index:
            return query
        if not all(
            key in point_memory for key in ("goal_tokens", "goal_valid")
        ):
            raise KeyError("v60 point memory lacks frozen MTU3D instruction tokens")
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v60 gate mode: {gate_mode}")
        with torch.no_grad():
            ranked = self.ranker(
                point_memory,
                {
                    "goal_tokens": point_memory["goal_tokens"],
                    "goal_valid": point_memory["goal_valid"],
                },
                return_attention=True,
            )
            context = ranked["candidate_context"]
            active = ranked["active"]
        dtype = self.bridge_down.weight.dtype
        delta = self.bridge_up(
            F.gelu(self.bridge_down(self.context_norm(context.to(dtype))))
        )
        quality = self._confidence_quality(point_memory).to(
            device=delta.device, dtype=delta.dtype
        )
        delta = delta * quality.unsqueeze(-1)
        delta = delta * active.unsqueeze(-1).to(delta.dtype)
        if gate_mode == "raw":
            gate = delta.new_ones(())
        elif gate_mode == "off":
            gate = delta.new_zeros(())
        else:
            gate = torch.tanh(self.gate_raw).to(delta.dtype)
        return query + (gate * delta).to(query.dtype)

    def public_gate(self) -> torch.Tensor:
        return torch.tanh(self.gate_raw)

    def public_fusion_scale(self) -> torch.Tensor:
        return self.public_gate().abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "architecture": (
                "frozen_pretrained_v59_instruction_candidate_token_context_"
                "rank32_bridge_after_layer3_before_layer4_v60"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_after_zero_based_layer": self.layer_index,
            "insertion_before_zero_based_layer": self.layer_index + 1,
            "insertion_count_per_forward": 1,
            "hidden_size": self.hidden_size,
            "bridge_rank": self.bridge_rank,
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "ranker_audit": self.ranker.audit(),
            "instruction_conditioning_source": (
                "same_forward_frozen_mtu3d_prompt_tokens"
            ),
            "second_language_model_used": False,
            "candidate_local_token_context_used": True,
            "global_scene_pool_used": False,
            "point_tokens_appended_to_mtu3d_mv": False,
            "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
            "quality_gate_source": "fixed_confidence_times_sqrt_token_coverage",
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "zero_gate_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "public_gate": float(self.public_gate().detach().cpu()),
        }


class MTU3DPTV3InstructionRankerFusionV60System(
    MTU3DPTV3CandidateMemoryV32System
):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        ranker: CandidateLocalPTV3InstructionTokenRankerV59,
        ranker_checkpoint_sha256: str,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        bridge_rank: int = 32,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        source_attention = (
            navigation_model.unified_encoder.unified_encoder[layer_index]
            .memory2ca["mv"]
            .multihead_attn
        )
        self.point_memory_adapter = PretrainedPTV3InstructionRankerQueryFusionV60(
            ranker,
            hidden_size=int(source_attention.embed_dim),
            bridge_rank=bridge_rank,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )


def configure_frozen_v60_training(
    system: MTU3DPTV3InstructionRankerFusionV60System,
) -> Dict[str, Any]:
    """Freeze Sonata, MTU3D and v59; train only the v60 bridge and gate."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for parameter in fusion.bridge_down.parameters():
        parameter.requires_grad = True
    for parameter in fusion.bridge_up.parameters():
        parameter.requires_grad = True
    fusion.gate_raw.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters()
        if parameter.requires_grad
    ]
    if any(
        name.startswith("navigation_model.")
        or name.startswith("point_encoder.")
        or ".ranker." in name
        for name in trainable
    ):
        raise RuntimeError("v60 pretrained backbone/ranker became trainable")
    return {
        "policy": "frozen_sonata_mtu3d_and_v59_ranker_bridge_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
    }
