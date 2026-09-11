"""V182: candidate-local high-resolution PTv3 memory after MTU3D layer 3.

The point source is the object-aware v77 local reader: every MTU3D candidate
reads only its own 64 high-resolution frozen PTv3 tokens, partitioned into
three metric shells, and same-source image semantics are used as key
conditioning rather than as a value shortcut.  The source is written exactly
once after frozen MTU3D layer 3 and before frozen layer 4.

V182 separates source learning from deployment reliability learning.  Phase A
trains the local reader with its candidate quality gate bypassed.  Phase B
freezes that source bit-for-bit and trains only a zero-initialized candidate
score.  The deployed update is

    tanh(candidate_score) * reconstruction_quality * has_local_ptv3 * delta

so the initial public model, a missing/failed reconstruction, an empty local
neighbourhood, and PTv3-zero all reproduce the point-free baseline exactly.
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
    V178_RECONSTRUCTION_FEATURE_COUNT,
    normalized_reconstruction_quality_features_v178,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V182_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182"
V182_SOURCE_SCHEMA = "nav3r-mtu3d-ptv3-layer34-source/v182"
V182_GATE_PARAMETER_FRAGMENTS = (
    ".quality_query_down.",
    ".quality_delta_down.",
    ".quality_feature_down.",
    ".quality_fusion.",
    ".quality_score_up.",
)


def _is_quality_gate_parameter(name: str) -> bool:
    return any(fragment in name for fragment in V182_GATE_PARAMETER_FRAGMENTS)


class Layer34CandidateQualityAttentionV182(
    ObjectAwareAlignedSemanticShellPTV3Attention
):
    """One frozen-source local read with an independent causal quality gate."""

    def __init__(
        self,
        *,
        point_feature_dim: int,
        hidden_size: int,
        semantic_feature_dim: int,
        shell_count: int,
        attention_rank: int = 64,
        lora_rank: int = 8,
        quality_rank: int = 16,
        quality_hidden_dim: int = 32,
    ) -> None:
        super().__init__(
            point_feature_dim=point_feature_dim,
            hidden_size=hidden_size,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
        if min(quality_rank, quality_hidden_dim) < 1:
            raise ValueError("v182 quality dimensions must be positive")
        self.quality_rank = int(quality_rank)
        self.quality_hidden_dim = int(quality_hidden_dim)
        self.quality_feature_norm = nn.LayerNorm(
            len(V178_QUALITY_FEATURE_NAMES), elementwise_affine=False
        )
        self.quality_query_norm = nn.LayerNorm(
            hidden_size, elementwise_affine=False
        )
        self.quality_delta_norm = nn.LayerNorm(
            hidden_size, elementwise_affine=False
        )
        self.quality_query_down = nn.Linear(
            hidden_size, quality_rank, bias=False
        )
        self.quality_delta_down = nn.Linear(
            hidden_size, quality_rank, bias=False
        )
        self.quality_feature_down = nn.Linear(
            len(V178_QUALITY_FEATURE_NAMES), quality_hidden_dim, bias=True
        )
        self.quality_fusion = nn.Linear(
            quality_hidden_dim + quality_rank * 3 + 2,
            quality_hidden_dim,
            bias=True,
        )
        self.quality_score_up = nn.Linear(quality_hidden_dim, 1, bias=True)
        # Public V182 is exactly the point-free baseline before phase B.
        nn.init.zeros_(self.quality_score_up.weight)
        nn.init.zeros_(self.quality_score_up.bias)
        self._last_quality_score: Optional[torch.Tensor] = None
        self._last_reconstruction_quality: Optional[torch.Tensor] = None
        self._last_content_active: Optional[torch.Tensor] = None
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

    @staticmethod
    def _reconstruction_quality(
        point_memory: Mapping[str, Any],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        features = point_memory.get("reconstruction_quality_features")
        if features is None and isinstance(
            point_memory.get("reconstruction_quality"), Mapping
        ):
            features = normalized_reconstruction_quality_features_v178(
                point_memory["reconstruction_quality"],
                device=device,
                dtype=dtype,
            )
        if features is None:
            return torch.zeros(batch_size, device=device, dtype=dtype)
        tensor = torch.nan_to_num(
            torch.as_tensor(features, device=device, dtype=dtype)
        )
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        expected = (batch_size, V178_RECONSTRUCTION_FEATURE_COUNT)
        if tensor.shape != expected:
            raise ValueError(
                f"v182 reconstruction quality shape {tensor.shape} != {expected}"
            )
        # Fixed, label-free physical quality multiplier.  It is intentionally
        # not learned from validation outcomes and cannot invert the source.
        return tensor.clamp(0.0, 1.0).mean(dim=-1)

    def _quality_score(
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
        if backbone.shape[:-1] != points.shape:
            raise ValueError("v182 backbone and local-point mask shapes differ")
        content_active = active & (
            backbone.detach().abs().amax(dim=-1).gt(0) & points
        ).any(dim=-1)
        dtype = self.quality_query_down.weight.dtype
        query_low = self.quality_query_down(
            self.quality_query_norm(torch.nan_to_num(query).to(dtype))
        )
        delta_low = self.quality_delta_down(
            self.quality_delta_norm(torch.nan_to_num(source_delta).to(dtype))
        )
        quality = self.quality_feature_down(
            self.quality_feature_norm(self.quality_features(point_memory).to(dtype))
        )
        scales = torch.cat(
            (
                torch.log1p(
                    torch.linalg.vector_norm(query.float(), dim=-1, keepdim=True)
                ),
                torch.log1p(
                    torch.linalg.vector_norm(
                        source_delta.float(), dim=-1, keepdim=True
                    )
                ),
            ),
            dim=-1,
        ).to(dtype)
        hidden = F.gelu(
            self.quality_fusion(
                torch.cat(
                    (
                        quality,
                        query_low,
                        delta_low,
                        query_low * delta_low,
                        scales,
                    ),
                    dim=-1,
                )
            )
        )
        score = self.quality_score_up(hidden).squeeze(-1)
        reconstruction = self._reconstruction_quality(
            point_memory,
            batch_size=query.shape[0],
            device=query.device,
            dtype=score.dtype,
        ).unsqueeze(1).expand_as(score)
        return score, reconstruction, content_active

    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        mode = str(point_memory["gate_mode"])
        if mode not in {"raw", "source_public", "public", "off", "score_only"}:
            raise ValueError(f"unknown v182 gate mode: {mode}")
        if mode in {"off", "score_only"}:
            diagnostic_memory = {
                key: value.clone() if torch.is_tensor(value) else value
                for key, value in point_memory.items()
            }
            diagnostic_memory["gate_mode"] = "score_only"
            super().forward(query, diagnostic_memory)
            self._last_quality_score = None
            self._last_reconstruction_quality = None
            self._last_content_active = None
            self._last_gate_audit = {
                "gate_mode": mode,
                "open_candidate_count": 0,
                "max_abs_public_delta": 0.0,
            }
            return query

        source_memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        # The source is trained/evaluated independently from the quality gate.
        source_memory["gate_mode"] = "raw"
        source_query = super().forward(query, source_memory)
        source_delta = source_query - query
        score, reconstruction, content_active = self._quality_score(
            query, source_delta, point_memory
        )
        self._last_quality_score = score
        self._last_reconstruction_quality = reconstruction
        self._last_content_active = content_active

        if mode in {"raw", "source_public"}:
            gate = content_active.to(source_delta.dtype)
        else:
            gate = (
                torch.tanh(score)
                * reconstruction
                * content_active.to(score.dtype)
            )
        output = query + gate.unsqueeze(-1).to(query.dtype) * source_delta
        active_gate = gate[content_active]
        self._last_gate_audit = {
            "gate_mode": mode,
            "active_candidate_count": int(content_active.sum().detach().cpu()),
            "nonzero_candidate_count": int(
                (content_active & gate.detach().ne(0)).sum().cpu()
            ),
            "mean_abs_gate": (
                float(active_gate.detach().abs().mean().cpu())
                if bool(content_active.any())
                else 0.0
            ),
            "mean_reconstruction_quality": (
                float(reconstruction[content_active].detach().mean().cpu())
                if bool(content_active.any())
                else 0.0
            ),
            "max_abs_source_delta": float(source_delta.detach().abs().max().cpu()),
            "max_abs_public_delta": float((output - query).detach().abs().max().cpu()),
            "formula": "tanh(candidate_score)*Q_recon*has_local_ptv3",
        }
        return output

    def last_quality_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self._last_quality_score is None
            or self._last_reconstruction_quality is None
            or self._last_content_active is None
        ):
            raise RuntimeError("v182 quality tensors requested before active forward")
        return (
            self._last_quality_score,
            self._last_reconstruction_quality,
            self._last_content_active,
        )

    def last_gate_audit(self) -> Dict[str, Any]:
        return dict(self._last_gate_audit)


class MTU3DCandidateLayer34QualityV182(MTU3DCandidateLocalPointMemoryV77):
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
        quality_rank: int = 16,
        quality_hidden_dim: int = 32,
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
        self.fusion = Layer34CandidateQualityAttentionV182(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source.multihead_attn.embed_dim),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
            quality_rank=quality_rank,
            quality_hidden_dim=quality_hidden_dim,
        )

    def audit(self) -> Dict[str, Any]:
        output = super().audit()
        output.update(
            {
                "schema": V182_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_conditioned_highres_ptv3_memory_once_after_"
                    "mtu3d_layer3_before_frozen_layer4_quality_gated_v182"
                ),
                "source_and_quality_trained_in_separate_phases": True,
                "candidate_quality_feature_names": list(V178_QUALITY_FEATURE_NAMES),
                "quality_gate_uses_candidate_query_and_source_delta": True,
                "quality_gate_zero_initialized": True,
                "quality_gate_formula": (
                    "tanh(candidate_score)*Q_recon*has_local_ptv3"
                ),
                "closed_gate_exact_point_free_baseline": True,
                "gate_audit": self.fusion.last_gate_audit(),
            }
        )
        return output


class MTU3DPTV3Layer34QualityV182System(MTU3DPTV3CandidateMemoryV77System):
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
        quality_rank: int = 16,
        quality_hidden_dim: int = 32,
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
        self.point_memory_adapter = MTU3DCandidateLayer34QualityV182(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
            quality_rank=quality_rank,
            quality_hidden_dim=quality_hidden_dim,
        )

    @staticmethod
    def _attach_quality_candidate_types(
        data_dict: Mapping[str, Any], point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        """Bind the frozen MTU3D candidate topology to v182 quality features."""
        candidate_is_object = data_dict.get("real_obj_pad_masks")
        if not torch.is_tensor(candidate_is_object):
            raise KeyError("v182 MTU3D batch lacks real_obj_pad_masks")
        candidate_is_object = candidate_is_object.bool()
        output = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        query_valid = output.get("query_valid")
        if not torch.is_tensor(query_valid) or candidate_is_object.shape != query_valid.shape:
            raise ValueError("v182 candidate type mask does not match query topology")
        existing = output.get("candidate_is_object")
        if torch.is_tensor(existing) and not torch.equal(
            existing.bool(), candidate_is_object
        ):
            raise RuntimeError("v182 cached candidate types disagree with MTU3D batch")
        output["candidate_is_object"] = candidate_is_object
        return output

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
        local = self._attach_quality_candidate_types(data_dict, local)
        reconstruction = data_dict.get("nav3r_reconstruction_quality")
        if isinstance(reconstruction, Mapping):
            local["reconstruction_quality"] = dict(reconstruction)
        return local

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: Mapping[str, Any],
    ) -> Dict[str, Any]:
        return super()._navigation_forward(
            data_dict,
            self._attach_quality_candidate_types(data_dict, point_memory),
        )

    @staticmethod
    def _mark(output: Dict[str, Any]) -> Dict[str, Any]:
        output["ptv3_gate_mode"] = (
            "layer3_to_layer4_candidate_zero_initialized_quality_gate_v182"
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
        if gate_mode not in {"raw", "source_public"}:
            return self._mark(
                super().forward_public_from_local_memory(*args, **kwargs)
            )
        if len(args) < 2:
            raise TypeError("v182 source mode requires data_dict and local_memory")
        data_dict, local_memory = args[:2]
        baseline_output = kwargs.get("baseline_output")
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        point_memory = _clone_tensor_container(dict(local_memory))
        point_memory["gate_mode"] = gate_mode
        output = self._navigation_forward(data_dict, point_memory)
        output = self._decorate_local_output(
            output, point_memory, gate_mode=gate_mode
        )
        return self._mark(output)


def configure_v182_source_training(
    system: MTU3DPTV3Layer34QualityV182System,
) -> Dict[str, Any]:
    """Phase A: train the local source; keep the quality gate frozen at zero."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    for name, parameter in system.named_parameters():
        if (
            name.startswith("point_memory_adapter.")
            and not _is_quality_gate_parameter(name)
            and not name.endswith("fusion.gate_raw")
        ):
            parameter.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any(_is_quality_gate_parameter(name) for name in trainable):
        raise RuntimeError("v182 source trainable boundary drifted")
    return {
        "schema": V182_SOURCE_SCHEMA,
        "phase": "candidate_local_source",
        "trainable_names": trainable,
        "trainable_parameter_count": int(
            sum(
                parameter.numel()
                for parameter in system.parameters()
                if parameter.requires_grad
            )
        ),
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def configure_v182_gate_training(
    system: MTU3DPTV3Layer34QualityV182System,
) -> Dict[str, Any]:
    """Phase B: freeze the learned source and train only candidate quality."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    for name, parameter in system.named_parameters():
        if name.startswith("point_memory_adapter.") and _is_quality_gate_parameter(name):
            parameter.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    if not trainable or any(
        not _is_quality_gate_parameter(name) for name in trainable
    ):
        raise RuntimeError("v182 gate trainable boundary drifted")
    return {
        "schema": V182_ADAPTER_SCHEMA,
        "phase": "zero_initialized_candidate_quality_gate",
        "trainable_names": trainable,
        "trainable_parameter_count": int(
            sum(
                parameter.numel()
                for parameter in system.parameters()
                if parameter.requires_grad
            )
        ),
        "architecture_audit": system.point_memory_adapter.audit(),
    }


def v182_source_state(
    system: MTU3DPTV3Layer34QualityV182System,
) -> Dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in system.named_parameters()
        if name.startswith("point_memory_adapter.")
        and not _is_quality_gate_parameter(name)
    }


def load_frozen_v182_source(
    system: MTU3DPTV3Layer34QualityV182System,
    state: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    named = dict(system.named_parameters())
    expected = {
        name
        for name in named
        if name.startswith("point_memory_adapter.")
        and not _is_quality_gate_parameter(name)
    }
    if set(state) != expected:
        raise RuntimeError(
            "v182 frozen source topology drifted: "
            f"missing={sorted(expected - set(state))[:4]}, "
            f"unexpected={sorted(set(state) - expected)[:4]}"
        )
    with torch.no_grad():
        for name in sorted(expected):
            value = torch.as_tensor(state[name])
            if value.shape != named[name].shape:
                raise RuntimeError(f"v182 source tensor shape drifted: {name}")
            named[name].copy_(
                value.to(device=named[name].device, dtype=named[name].dtype)
            )
    return {
        "schema": V182_SOURCE_SCHEMA,
        "source_parameter_count": len(expected),
        "source_parameter_names": sorted(expected),
        "quality_gate_parameter_names_loaded": [],
        "complete": True,
    }
