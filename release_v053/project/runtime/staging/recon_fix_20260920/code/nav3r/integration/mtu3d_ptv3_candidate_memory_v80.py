"""Zero-initialized semantic channel gate on a frozen v77 geometry bridge.

V80 is a second-stage splice: all pretrained models and all learned v77 point
memory weights are frozen.  Only a bounded 768-channel gain is learned.  The
gain multiplies v77's existing PTv3 content according to the already aligned
object-semantic compatibility, starts at exact v77 behavior, and cannot create
an update when the PTv3 content is zero.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v77 import MTU3DPTV3CandidateMemoryV77System
from .mtu3d_ptv3_candidate_memory_v79 import (
    MTU3DCandidateLocalPointMemoryV79,
    SemanticGatedPTV3ContentAttention,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V80_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-frozen-v77-semantic-channel-gate/v80"


class FrozenBaseSemanticChannelGateAttention(
    SemanticGatedPTV3ContentAttention
):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.semantic_channel_gain_raw = torch.nn.Parameter(
            torch.zeros(self.hidden_size)
        )

    def _compose_delta(
        self,
        *,
        content: torch.Tensor,
        context: torch.Tensor,
        point_aux: torch.Tensor,
        semantic_aux: torch.Tensor,
        point_memory: Mapping[str, Any],
        query_valid: torch.Tensor,
        has_points: torch.Tensor,
    ) -> torch.Tensor:
        del context
        semantic_gate = self._semantic_content_gate(
            semantic_aux=semantic_aux,
            point_memory=point_memory,
            query_valid=query_valid,
            has_points=has_points,
        )
        channel_gain = torch.tanh(self.semantic_channel_gain_raw).to(
            content.dtype
        )
        multiplier = 1.0 + semantic_gate.unsqueeze(-1) * channel_gain
        gated_content = content * multiplier
        point_rank = torch.tanh(self._center_valid(point_aux, query_valid))
        delta = gated_content + point_rank.unsqueeze(-1) * self.rank_value_direction
        return delta * has_points.unsqueeze(-1).to(delta.dtype)


class MTU3DCandidateLocalPointMemoryV80(MTU3DCandidateLocalPointMemoryV79):
    def __init__(
        self,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        source = navigation_model.unified_encoder.unified_encoder[
            layer_index
        ].memory2ca["mv"]
        self.fusion = FrozenBaseSemanticChannelGateAttention(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source.multihead_attn.embed_dim),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "architecture": (
                    "zero_initialized_semantic_channel_gate_over_frozen_v77_"
                    "ptv3_content_after_layer3_before_layer4_v80"
                ),
                "phase1_v77_base_frozen_during_phase2": True,
                "phase2_trainable_parameter": "semantic_channel_gain_raw",
                "phase2_trainable_parameter_count": int(
                    self.fusion.semantic_channel_gain_raw.numel()
                ),
                "semantic_channel_gain_zero_initial_is_exact_v77": True,
                "semantic_path_can_create_update_without_ptv3": False,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV80System(MTU3DPTV3CandidateMemoryV77System):
    def __init__(
        self,
        point_encoder: torch.nn.Module,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        attention_rank: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV80(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )


def load_frozen_v77_base(
    system: MTU3DPTV3CandidateMemoryV80System,
    state: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    named = dict(system.named_parameters())
    gain_name = "point_memory_adapter.fusion.semantic_channel_gain_raw"
    expected = {
        name
        for name in named
        if name.startswith("point_memory_adapter.") and name != gain_name
    }
    if set(state) != expected:
        missing = sorted(expected.difference(state))
        unexpected = sorted(set(state).difference(expected))
        raise RuntimeError(
            f"v80/v77 base tensor names drifted; missing={missing[:4]}, "
            f"unexpected={unexpected[:4]}"
        )
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device, named[name].dtype))
        named[gain_name].zero_()
    return {
        "loaded_v77_tensor_count": len(state),
        "semantic_channel_gain_zero_initialized": bool(
            torch.count_nonzero(named[gain_name]).item() == 0
        ),
    }


def configure_frozen_v80_training(
    system: MTU3DPTV3CandidateMemoryV80System,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    gain = system.point_memory_adapter.fusion.semantic_channel_gain_raw
    gain.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    expected = ["point_memory_adapter.fusion.semantic_channel_gain_raw"]
    if trainable != expected:
        raise RuntimeError(f"v80 trainable boundary drifted: {trainable}")
    return {
        "policy": "frozen_sonata_mtu3d_and_v77_base_semantic_channel_gain_only",
        "trainable_parameter_count": int(gain.numel()),
        "trainable_names": trainable,
        "architecture_audit": system.point_memory_adapter.audit(),
    }

