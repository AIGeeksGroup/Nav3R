"""V180: one layer3->4 PTv3 read plus a frozen-source dual abstention gate.

The source path follows the candidate-conditioned high-resolution memory
contract: 64 local PTv3 points, same-source semantics only as attention
conditioning, and one residual after MTU3D layer 3 before frozen layer 4.
Source learning and reliability learning are intentionally separate.  Phase A
trains only the local source.  Phase B freezes that source bit-for-bit and
trains two candidate heads that estimate rescue and harm.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory import _clone_tensor_container
from .mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DCandidateLocalPointMemoryV77,
    MTU3DPTV3CandidateMemoryV77System,
    ObjectAwareAlignedSemanticShellPTV3Attention,
)
from .mtu3d_ptv3_early_quality_gate_v178 import (
    CandidateRelativeEarlyQualityAttentionV178,
    V178_QUALITY_FEATURE_NAMES,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V180_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-layer3-dual-abstention-adapter/v180"
V180_SOURCE_SCHEMA = "nav3r-mtu3d-ptv3-layer3-source/v180"
V180_GATE_PARAMETER_FRAGMENTS = (
    ".gate_query_down.",
    ".gate_delta_down.",
    ".gate_quality_down.",
    ".gate_fusion.",
    ".rescue_up.",
    ".harm_up.",
)


class Layer3CandidateDualAbstentionAttentionV180(
    ObjectAwareAlignedSemanticShellPTV3Attention
):
    """A v77-compatible local source with a separate candidate dual gate."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        semantic_feature_dim: int,
        shell_count: int,
        attention_rank: int = 64,
        lora_rank: int = 8,
        gate_rank: int = 16,
        gate_hidden_dim: int = 32,
        initial_rescue_logit: float = 4.0,
        initial_harm_logit: float = -4.0,
    ) -> None:
        super().__init__(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        if min(gate_rank, gate_hidden_dim) < 1:
            raise ValueError("v180 gate dimensions must be positive")
        self.gate_rank = int(gate_rank)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.gate_quality_norm = nn.LayerNorm(
            len(V178_QUALITY_FEATURE_NAMES), elementwise_affine=False
        )
        self.gate_query_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.gate_delta_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.gate_query_down = nn.Linear(hidden_size, gate_rank, bias=False)
        self.gate_delta_down = nn.Linear(hidden_size, gate_rank, bias=False)
        self.gate_quality_down = nn.Linear(
            len(V178_QUALITY_FEATURE_NAMES), gate_hidden_dim, bias=True
        )
        self.gate_fusion = nn.Linear(
            gate_hidden_dim + gate_rank * 3 + 2,
            gate_hidden_dim,
            bias=True,
        )
        self.rescue_up = nn.Linear(gate_hidden_dim, 1, bias=True)
        self.harm_up = nn.Linear(gate_hidden_dim, 1, bias=True)
        nn.init.zeros_(self.rescue_up.weight)
        nn.init.constant_(self.rescue_up.bias, float(initial_rescue_logit))
        nn.init.zeros_(self.harm_up.weight)
        nn.init.constant_(self.harm_up.bias, float(initial_harm_logit))
        self._last_rescue_logit: Optional[torch.Tensor] = None
        self._last_harm_logit: Optional[torch.Tensor] = None
        self._last_gate_active: Optional[torch.Tensor] = None
        self._last_gate_audit: Dict[str, Any] = {}

    @staticmethod
    def _scalar(
        point_memory: Mapping[str, Any], key: str, reference: torch.Tensor
    ) -> torch.Tensor:
        return CandidateRelativeEarlyQualityAttentionV178._scalar(
            point_memory, key, reference
        )

    def quality_features(self, point_memory: Mapping[str, Any]) -> torch.Tensor:
        return CandidateRelativeEarlyQualityAttentionV178.quality_features(
            self, point_memory
        )

    def _gate_logits(
        self,
        query: torch.Tensor,
        source_delta: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        points = point_memory["local_point_mask"].bool()
        queries = point_memory["query_valid"].bool()
        active = queries & points.any(dim=-1)
        backbone = torch.nan_to_num(
            torch.as_tensor(
                point_memory["local_backbone_features"], device=query.device
            )
        )
        content_active = active & (
            backbone.detach().abs().amax(dim=-1).gt(0) & points
        ).any(dim=-1)
        dtype = self.gate_query_down.weight.dtype
        query_low = self.gate_query_down(
            self.gate_query_norm(torch.nan_to_num(query).to(dtype))
        )
        delta_low = self.gate_delta_down(
            self.gate_delta_norm(torch.nan_to_num(source_delta).to(dtype))
        )
        quality = self.gate_quality_down(
            self.gate_quality_norm(self.quality_features(point_memory).to(dtype))
        )
        interaction = query_low * delta_low
        query_scale = torch.linalg.vector_norm(query.float(), dim=-1, keepdim=True)
        delta_scale = torch.linalg.vector_norm(
            source_delta.float(), dim=-1, keepdim=True
        )
        scale_features = torch.cat(
            (
                torch.log1p(query_scale),
                torch.log1p(delta_scale),
            ),
            dim=-1,
        ).to(dtype)
        hidden = F.gelu(
            self.gate_fusion(
                torch.cat(
                    (quality, query_low, delta_low, interaction, scale_features),
                    dim=-1,
                )
            )
        )
        rescue = self.rescue_up(hidden).squeeze(-1)
        harm = self.harm_up(hidden).squeeze(-1)
        inactive_fill = torch.finfo(rescue.dtype).min
        rescue = torch.where(content_active, rescue, rescue.new_full((), inactive_fill))
        harm = torch.where(content_active, harm, harm.new_full((), -inactive_fill))
        return rescue, harm, content_active

    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        mode = str(point_memory["gate_mode"])
        if mode not in {"raw", "source_public", "public", "off"}:
            raise ValueError(f"unknown v180 gate mode: {mode}")
        if mode == "off":
            score_memory = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in point_memory.items()
            }
            # V76/V77 expose point and semantic training auxiliaries after the
            # hook.  ``score_only`` computes those diagnostics while returning
            # the incoming query exactly, avoiding 0*NaN arithmetic.
            score_memory["gate_mode"] = "score_only"
            super().forward(query, score_memory)
            self._last_rescue_logit = None
            self._last_harm_logit = None
            self._last_gate_active = None
            self._last_gate_audit = {
                "gate_mode": mode,
                "open_candidate_count": 0,
                "max_abs_delta": 0.0,
            }
            return query

        source_memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        # During Phase A ``raw`` supplies gradients to every source tensor.
        # Phase B diagnostics use ``source_public`` so the frozen learned source
        # scale is preserved while the dual gate is bypassed.
        source_memory["gate_mode"] = "raw" if mode == "raw" else "public"
        source_query = super().forward(query, source_memory)
        source_delta = source_query - query
        rescue_logit, harm_logit, content_active = self._gate_logits(
            query, source_delta, point_memory
        )
        rescue_probability = torch.sigmoid(rescue_logit)
        harm_probability = torch.sigmoid(harm_logit)
        self._last_rescue_logit = rescue_logit
        self._last_harm_logit = harm_logit
        self._last_gate_active = content_active

        if mode in {"raw", "source_public"}:
            gate = content_active.to(source_delta.dtype)
        else:
            hard = (
                rescue_probability.ge(0.5) & harm_probability.lt(0.5)
            ).to(source_delta.dtype)
            gate = (
                hard
                + rescue_probability
                * (1.0 - harm_probability)
                - (
                    rescue_probability
                    * (1.0 - harm_probability)
                ).detach()
                if self.training
                else hard
            )
            gate = gate * content_active.to(gate.dtype)
        output = query + gate.unsqueeze(-1).to(query.dtype) * source_delta
        self._last_gate_audit = {
            "gate_mode": mode,
            "active_candidate_count": int(content_active.sum().detach().cpu()),
            "open_candidate_count": int(
                (content_active & gate.detach().gt(0.5)).sum().cpu()
            ),
            "open_fraction": (
                float(gate[content_active].detach().mean().cpu())
                if bool(content_active.any())
                else 0.0
            ),
            "rescue_probability_mean": (
                float(rescue_probability[content_active].detach().mean().cpu())
                if bool(content_active.any())
                else 0.0
            ),
            "harm_probability_mean": (
                float(harm_probability[content_active].detach().mean().cpu())
                if bool(content_active.any())
                else 0.0
            ),
            "max_abs_source_delta": float(source_delta.detach().abs().max().cpu()),
            "max_abs_public_delta": float((output - query).detach().abs().max().cpu()),
        }
        return output

    def last_gate_logits(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._last_rescue_logit is None
            or self._last_harm_logit is None
            or self._last_gate_active is None
        ):
            raise RuntimeError("v180 gate logits requested before an active forward")
        return (
            self._last_rescue_logit,
            self._last_harm_logit,
            self._last_gate_active,
        )

    def last_gate_audit(self) -> Dict[str, Any]:
        return dict(self._last_gate_audit)


class MTU3DCandidateLayer3DualGateV180(MTU3DCandidateLocalPointMemoryV77):
    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        attention_rank: int = 64,
        lora_rank: int = 8,
        gate_rank: int = 16,
        gate_hidden_dim: int = 32,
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
        self.fusion = Layer3CandidateDualAbstentionAttentionV180(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source.multihead_attn.embed_dim),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
            gate_rank=gate_rank,
            gate_hidden_dim=gate_hidden_dim,
        )

    def audit(self) -> Dict[str, Any]:
        output = super().audit()
        output.update(
            {
                "schema": V180_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_conditioned_highres_ptv3_local_memory_once_after_"
                    "mtu3d_layer3_before_frozen_layer4_with_dual_abstention"
                ),
                "source_and_gate_trained_in_separate_phases": True,
                "candidate_quality_feature_names": list(V178_QUALITY_FEATURE_NAMES),
                "gate_uses_candidate_query_and_source_delta": True,
                "rescue_and_harm_heads_are_separate": True,
                "closed_gate_exact_point_free_baseline": True,
                "gate_audit": self.fusion.last_gate_audit(),
            }
        )
        return output


class MTU3DPTV3Layer3DualGateV180System(MTU3DPTV3CandidateMemoryV77System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        attention_rank: int = 64,
        lora_rank: int = 8,
        gate_rank: int = 16,
        gate_hidden_dim: int = 32,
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
        self.point_memory_adapter = MTU3DCandidateLayer3DualGateV180(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
            gate_rank=gate_rank,
            gate_hidden_dim=gate_hidden_dim,
        )

    def _point_memory(
        self,
        data_dict: Mapping[str, Any],
        point_cache: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        local = super()._point_memory(
            data_dict, point_cache, gate_mode=gate_mode
        )
        reconstruction = data_dict.get("nav3r_reconstruction_quality")
        if isinstance(reconstruction, Mapping):
            local["reconstruction_quality"] = dict(reconstruction)
        return local

    @staticmethod
    def _mark(output: Dict[str, Any]) -> Dict[str, Any]:
        output["ptv3_gate_mode"] = (
            "layer3_to_layer4_candidate_rescue_harm_dual_abstention"
        )
        output["ptv3_layer3_single_injection_enabled"] = True
        output["ptv3_post_logit_residual_enabled"] = False
        return output

    def forward_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark(super().forward_from_point_cache(*args, **kwargs))

    def forward_public_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark(
            super().forward_public_from_point_cache(*args, **kwargs)
        )

    def forward_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark(super().forward_from_local_memory(*args, **kwargs))

    def forward_public_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        gate_mode = str(kwargs.get("gate_mode", "public"))
        if gate_mode != "source_public":
            return self._mark(
                super().forward_public_from_local_memory(*args, **kwargs)
            )
        if len(args) < 2:
            raise TypeError("v180 source_public requires data_dict and local_memory")
        data_dict, local_memory = args[:2]
        baseline_output = kwargs.get("baseline_output")
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        point_memory = _clone_tensor_container(dict(local_memory))
        point_memory["gate_mode"] = "source_public"
        output = self._navigation_forward(data_dict, point_memory)
        output = self._decorate_local_output(
            output, point_memory, gate_mode="source_public"
        )
        return self._mark(output)


def _is_gate_parameter(name: str) -> bool:
    return any(fragment in name for fragment in V180_GATE_PARAMETER_FRAGMENTS)


def configure_v180_source_training(
    system: MTU3DPTV3Layer3DualGateV180System,
) -> Dict[str, Any]:
    """Phase A: train only the local point source, never the dual gate."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    for name, parameter in system.named_parameters():
        if name.startswith("point_memory_adapter.") and not _is_gate_parameter(name):
            parameter.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any(_is_gate_parameter(name) for name in trainable):
        raise RuntimeError("v180 source trainable boundary drifted")
    return {
        "schema": V180_SOURCE_SCHEMA,
        "phase": "source",
        "trainable_names": trainable,
        "trainable_parameter_count": int(
            sum(parameter.numel() for parameter in system.parameters() if parameter.requires_grad)
        ),
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def configure_v180_gate_training(
    system: MTU3DPTV3Layer3DualGateV180System,
) -> Dict[str, Any]:
    """Phase B: freeze the learned source and train only rescue/harm gating."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    for name, parameter in system.named_parameters():
        if name.startswith("point_memory_adapter.") and _is_gate_parameter(name):
            parameter.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any(not _is_gate_parameter(name) for name in trainable):
        raise RuntimeError("v180 gate trainable boundary drifted")
    return {
        "schema": V180_ADAPTER_SCHEMA,
        "phase": "dual_abstention_gate",
        "trainable_names": trainable,
        "trainable_parameter_count": int(
            sum(parameter.numel() for parameter in system.parameters() if parameter.requires_grad)
        ),
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def v180_source_state(
    system: MTU3DPTV3Layer3DualGateV180System,
) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.named_parameters()
        if name.startswith("point_memory_adapter.") and not _is_gate_parameter(name)
    }


def load_frozen_v180_source(
    system: MTU3DPTV3Layer3DualGateV180System,
    state: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    named = dict(system.named_parameters())
    expected = {
        name
        for name in named
        if name.startswith("point_memory_adapter.") and not _is_gate_parameter(name)
    }
    if set(state) != expected:
        raise RuntimeError(
            "v180 frozen source topology drifted: "
            f"missing={sorted(expected - set(state))[:4]}, "
            f"unexpected={sorted(set(state) - expected)[:4]}"
        )
    with torch.no_grad():
        for name in sorted(expected):
            value = torch.as_tensor(state[name])
            if value.shape != named[name].shape:
                raise RuntimeError(f"v180 source tensor shape drifted: {name}")
            named[name].copy_(
                value.to(device=named[name].device, dtype=named[name].dtype)
            )
    return {
        "schema": V180_SOURCE_SCHEMA,
        "source_parameter_count": len(expected),
        "source_parameter_names": sorted(expected),
        "gate_parameter_names_loaded": [],
        "complete": True,
    }
