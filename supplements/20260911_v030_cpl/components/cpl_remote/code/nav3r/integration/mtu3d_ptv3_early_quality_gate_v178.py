"""V178: candidate-relative quality gating inside early MTU3D SRT layers.

V171 already places candidate-owned high-resolution PTv3 tokens before the
spatial reasoning operation in frozen MTU3D layers 1--3.  Its reconstruction
reliability, however, is only a soft 0--2 multiplier and cannot abstain for an
individual candidate.  V178 retains the exact v171 source path and adds one
deployment-visible hard quality decision per candidate and per early layer.

The gate uses only causal quantities available before the action: local point
confidence, repeat observations, age, semantic coverage, metric shells,
compactness, candidate-relative quality and an optional normalized global
reconstruction-quality vector.  ``raw`` exposes the unchanged v171 source,
``public`` applies the learned hard gate, and ``off`` is the exact frozen
MTU3D baseline.  Thus a closed gate, no local points, or PTv3-zero cannot
create a generic task-adapter shortcut.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_early_token_ground_v171 import (
    MTU3DEarlyCandidateTokenGroundV171,
    MTU3DPTV3EarlyTokenGroundV171System,
)
from .mtu3d_ptv3_early_token_srt_v170 import (
    FrozenMVLoRACandidateTokenAttentionV170,
    V170_LOCAL_SHELLS,
)


V178_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-early-quality-gate-adapter/v178"
V178_RECONSTRUCTION_FEATURE_COUNT = 6
V178_CANDIDATE_FEATURE_NAMES = (
    "mean_point_confidence",
    "std_point_confidence",
    "mean_log_observation_count",
    "repeated_observation_fraction",
    "mean_point_freshness",
    "local_evidence_fraction",
    "same_source_semantic_fraction",
    "near_shell_fraction",
    "middle_shell_fraction",
    "far_shell_fraction",
    "mean_normalized_distance",
    "std_normalized_distance",
    "candidate_is_object",
)
V178_RELATIVE_FEATURE_NAMES = tuple(
    f"relative_{name}" for name in V178_CANDIDATE_FEATURE_NAMES[:-1]
)
V178_RECONSTRUCTION_FEATURE_NAMES = (
    "reconstruction_acceptance_rate",
    "reconstruction_median_depth_quality",
    "reconstruction_p90_depth_quality",
    "reconstruction_trusted_voxel_mass",
    "reconstruction_cumulative_point_mass",
    "reconstruction_scale_match_mass",
)


def normalized_reconstruction_quality_features_v178(
    snapshot: Optional[Mapping[str, Any]],
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Normalize one causal v177 reconstruction snapshot to six [0,1] values.

    The constants are fixed physical/count scales, not statistics fitted to
    validation outcomes.  Only ``last_accepted`` is used so a rejected update
    cannot masquerade as evidence delivered to PTv3.
    """

    if snapshot is None:
        return torch.zeros(
            V178_RECONSTRUCTION_FEATURE_COUNT, device=device, dtype=dtype
        )
    accepted = snapshot.get("last_accepted")
    if not isinstance(accepted, Mapping):
        accepted = {}

    def finite(name: str, default: float = 0.0) -> float:
        try:
            value = float(accepted.get(name, default))
        except (TypeError, ValueError):
            value = default
        return value if math.isfinite(value) else default

    try:
        acceptance = float(snapshot.get("acceptance_rate", 0.0))
    except (TypeError, ValueError):
        acceptance = 0.0
    if not math.isfinite(acceptance):
        acceptance = 0.0
    median_error = max(finite("metric_depth_error_median_m"), 0.0)
    p90_error = max(finite("metric_depth_error_p90_m"), 0.0)

    def count_mass(name: str, reference: float) -> float:
        return min(
            max(math.log1p(max(finite(name), 0.0)) / math.log1p(reference), 0.0),
            1.0,
        )

    values = (
        min(max(acceptance, 0.0), 1.0),
        math.exp(-median_error / 0.10),
        math.exp(-p90_error / 0.25),
        count_mass("ptv3_trusted_voxels", 131072.0),
        count_mass("cumulative_points", 131072.0),
        count_mass("scale_match_count", 65536.0),
    )
    return torch.tensor(values, device=device, dtype=dtype)
V178_QUALITY_FEATURE_NAMES = (
    V178_CANDIDATE_FEATURE_NAMES
    + V178_RELATIVE_FEATURE_NAMES
    + V178_RECONSTRUCTION_FEATURE_NAMES
    + ("reconstruction_quality_available",)
)


def _masked_candidate_mean(
    values: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    weight = valid.unsqueeze(-1).to(values.dtype)
    return (values * weight).sum(dim=1, keepdim=True) / weight.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)


def _masked_point_moments(
    values: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = valid.to(values.dtype)
    count = weight.sum(dim=-1).clamp_min(1.0)
    mean = (values * weight).sum(dim=-1) / count
    variance = (
        (values - mean.unsqueeze(-1)).square() * weight
    ).sum(dim=-1) / count
    return mean, variance.clamp_min(0.0).sqrt()


class CandidateRelativeEarlyQualityAttentionV178(
    FrozenMVLoRACandidateTokenAttentionV170
):
    """V171 early-token read with a candidate-local hard safety gate."""

    def __init__(
        self,
        source_cross_attention: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        shell_count: int = len(V170_LOCAL_SHELLS),
        rank: int = 8,
        alpha: float = 8.0,
        coordinate_scale_m: float = 3.0,
        quality_hidden_dim: int = 32,
        initial_open_logit: float = 4.0,
    ) -> None:
        super().__init__(
            source_cross_attention,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            rank=rank,
            alpha=alpha,
            coordinate_scale_m=coordinate_scale_m,
        )
        if shell_count != 3:
            raise ValueError("v178 quality features require the fixed three shells")
        if quality_hidden_dim < 1:
            raise ValueError("v178 quality hidden dimension must be positive")
        self.quality_hidden_dim = int(quality_hidden_dim)
        self.quality_norm = nn.LayerNorm(
            len(V178_QUALITY_FEATURE_NAMES), elementwise_affine=False
        )
        self.quality_down = nn.Linear(
            len(V178_QUALITY_FEATURE_NAMES), self.quality_hidden_dim, bias=True
        )
        self.quality_up = nn.Linear(self.quality_hidden_dim, 1, bias=True)
        nn.init.zeros_(self.quality_up.weight)
        nn.init.constant_(self.quality_up.bias, float(initial_open_logit))
        self._last_quality_audit: Dict[str, Any] = {}
        self._last_quality_probability: Optional[torch.Tensor] = None
        self._last_quality_active: Optional[torch.Tensor] = None

    @staticmethod
    def _scalar(
        point_memory: Mapping[str, Any],
        key: str,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return torch.zeros_like(reference)
        value = torch.as_tensor(
            value, device=reference.device, dtype=reference.dtype
        )
        if value.ndim == reference.ndim + 1 and value.shape[-1] == 1:
            value = value.squeeze(-1)
        if value.shape != reference.shape:
            raise ValueError(f"v178 {key} shape {value.shape} != {reference.shape}")
        return torch.nan_to_num(value)

    def quality_features(self, point_memory: Mapping[str, Any]) -> torch.Tensor:
        points = point_memory["local_point_mask"].bool()
        queries = point_memory["query_valid"].bool()
        active = queries & points.any(dim=-1)
        distance = torch.nan_to_num(
            torch.as_tensor(point_memory["local_point_distance"])
        ).float()
        confidence = self._scalar(
            point_memory, "local_confidence", distance
        ).clamp(0.0, 1.0)
        observations = torch.log1p(
            self._scalar(
                point_memory, "local_observation_count", distance
            ).clamp_min(0.0)
        )
        age = self._scalar(point_memory, "local_age", distance).abs()
        age_scale = age[points].amax().clamp_min(1.0) if bool(points.any()) else 1.0
        freshness = torch.exp(-age / age_scale)
        confidence_mean, confidence_std = _masked_point_moments(
            confidence, points
        )
        observation_mean, _ = _masked_point_moments(observations, points)
        freshness_mean, _ = _masked_point_moments(freshness, points)
        normalized_distance = (distance / self.coordinate_scale_m).clamp(0.0, 4.0)
        distance_mean, distance_std = _masked_point_moments(
            normalized_distance, points
        )
        point_count = points.sum(dim=-1).clamp_min(1).float()
        evidence_fraction = points.float().mean(dim=-1)
        repeated_fraction = (
            (observations >= torch.log(torch.tensor(3.0, device=points.device)))
            & points
        ).sum(dim=-1).float() / point_count
        semantic = torch.as_tensor(
            point_memory.get("local_semantic_mask", points),
            device=points.device,
            dtype=torch.bool,
        ) & points
        semantic_fraction = semantic.sum(dim=-1).float() / point_count
        shell = torch.as_tensor(
            point_memory["local_shell_index"], device=points.device
        ).long()
        shell_fractions = [
            ((shell == index) & points).sum(dim=-1).float() / point_count
            for index in range(3)
        ]
        candidate_is_object = torch.as_tensor(
            point_memory["candidate_is_object"],
            device=points.device,
            dtype=torch.bool,
        ).float()
        absolute = torch.stack(
            (
                confidence_mean,
                confidence_std,
                torch.tanh(observation_mean),
                repeated_fraction,
                freshness_mean,
                evidence_fraction,
                semantic_fraction,
                *shell_fractions,
                distance_mean,
                distance_std,
                candidate_is_object,
            ),
            dim=-1,
        )
        relative_source = absolute[..., :-1]
        relative = relative_source - _masked_candidate_mean(
            relative_source, active
        )

        batch = absolute.shape[0]
        reconstruction = point_memory.get("reconstruction_quality_features")
        if reconstruction is None and isinstance(
            point_memory.get("reconstruction_quality"), Mapping
        ):
            reconstruction = normalized_reconstruction_quality_features_v178(
                point_memory["reconstruction_quality"],
                device=absolute.device,
                dtype=absolute.dtype,
            )
        if reconstruction is None:
            reconstruction_tensor = absolute.new_zeros(
                (batch, V178_RECONSTRUCTION_FEATURE_COUNT)
            )
            reconstruction_available = absolute.new_zeros((batch, 1))
        else:
            reconstruction_tensor = torch.nan_to_num(
                torch.as_tensor(
                    reconstruction,
                    device=absolute.device,
                    dtype=absolute.dtype,
                )
            )
            if reconstruction_tensor.ndim == 1:
                reconstruction_tensor = reconstruction_tensor.unsqueeze(0)
            expected = (batch, V178_RECONSTRUCTION_FEATURE_COUNT)
            if reconstruction_tensor.shape != expected:
                raise ValueError(
                    "v178 reconstruction quality shape "
                    f"{reconstruction_tensor.shape} != {expected}"
                )
            reconstruction_tensor = reconstruction_tensor.clamp(0.0, 1.0)
            reconstruction_available = absolute.new_ones((batch, 1))
        reconstruction_tensor = reconstruction_tensor.unsqueeze(1).expand(
            -1, absolute.shape[1], -1
        )
        reconstruction_available = reconstruction_available.unsqueeze(1).expand(
            -1, absolute.shape[1], -1
        )
        features = torch.cat(
            (
                absolute,
                relative,
                reconstruction_tensor,
                reconstruction_available,
            ),
            dim=-1,
        )
        if features.shape[-1] != len(V178_QUALITY_FEATURE_NAMES):
            raise RuntimeError("v178 quality feature topology drifted")
        return features * queries.unsqueeze(-1).to(features.dtype)

    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        source = super().forward(query, point_memory)
        source_delta = source - query
        points = point_memory["local_point_mask"].bool()
        active = point_memory["query_valid"].bool() & points.any(dim=-1)
        backbone = torch.nan_to_num(
            torch.as_tensor(
                point_memory["local_backbone_features"], device=points.device
            )
        )
        if backbone.shape[:-1] != points.shape:
            raise ValueError(
                "v178 local_backbone_features shape does not match "
                f"local_point_mask: {backbone.shape[:-1]} != {points.shape}"
            )
        content_active = active & (
            backbone.detach().abs().amax(dim=-1).gt(0) & points
        ).any(dim=-1)
        features = self.quality_features(point_memory).to(self.quality_down.weight.dtype)
        logit = self.quality_up(
            F.gelu(self.quality_down(self.quality_norm(features)))
        ).squeeze(-1)
        # A quality score is meaningful only when the frozen PTv3 value source
        # contains actual content.  This makes PTv3-zero an explicitly closed
        # hard gate instead of relying on a zero value vector to cancel an open
        # gate downstream.
        probability = torch.sigmoid(logit) * content_active.to(logit.dtype)
        self._last_quality_probability = probability
        self._last_quality_active = active
        gate_mode = str(point_memory["gate_mode"])
        if gate_mode == "raw":
            quality_gate = active.to(logit.dtype)
        elif gate_mode == "off":
            quality_gate = torch.zeros_like(probability)
        elif gate_mode == "public":
            hard = probability.ge(0.5).to(probability.dtype)
            quality_gate = (
                hard + probability - probability.detach()
                if self.training
                else hard
            )
        else:
            raise ValueError(f"unknown v178 gate mode: {gate_mode}")
        output = query + quality_gate.unsqueeze(-1).to(query.dtype) * source_delta
        self._last_quality_audit = {
            "active_candidate_count": int(active.sum().detach().cpu()),
            "ptv3_content_active_candidate_count": int(
                content_active.sum().detach().cpu()
            ),
            "quality_probability_mean": (
                float(probability[active].mean().detach().cpu())
                if bool(active.any())
                else 0.0
            ),
            "quality_gate_open_fraction": (
                float(quality_gate[active].detach().mean().cpu())
                if bool(active.any())
                else 0.0
            ),
            "raw_bypasses_quality_gate": gate_mode == "raw",
            "closed_candidate_count": int(
                (active & quality_gate.detach().eq(0)).sum().cpu()
            ),
            "max_abs_quality_gated_delta": float(
                (output - query).detach().abs().max().cpu()
            ),
        }
        return output

    def last_quality_audit(self) -> Dict[str, Any]:
        return dict(self._last_quality_audit)

    def last_quality_probability_mean(self) -> torch.Tensor:
        if self._last_quality_probability is None or self._last_quality_active is None:
            raise RuntimeError("v178 quality probability requested before a forward")
        active = self._last_quality_active
        if not bool(active.any()):
            return self._last_quality_probability.sum() * 0.0
        return self._last_quality_probability[active].mean()


class MTU3DEarlyCandidateQualityGroundV178(MTU3DEarlyCandidateTokenGroundV171):
    """Three early v171 token reads with per-layer candidate quality gates."""

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        shell_count: int = len(V170_LOCAL_SHELLS),
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        quality_hidden_dim: int = 32,
    ) -> None:
        super().__init__(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        layers: Dict[str, nn.Module] = {}
        for index in self.layer_indices:
            source = navigation_model.unified_encoder.unified_encoder[
                index
            ].memory2ca["mv"]
            layers[str(index)] = CandidateRelativeEarlyQualityAttentionV178(
                source,
                point_feature_dim=point_feature_dim,
                semantic_feature_dim=semantic_feature_dim,
                shell_count=shell_count,
                rank=lora_rank,
                alpha=lora_alpha,
                quality_hidden_dim=quality_hidden_dim,
            )
        self.layers = nn.ModuleDict(layers)
        self.quality_hidden_dim = int(quality_hidden_dim)

    def audit(self) -> Dict[str, Any]:
        output = super().audit()
        output.update(
            {
                "schema": V178_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_relative_quality_gated_highres_ptv3_tokens_"
                    "inside_early_mtu3d_srt"
                ),
                "quality_feature_names": list(V178_QUALITY_FEATURE_NAMES),
                "quality_hidden_dim": self.quality_hidden_dim,
                "candidate_level_hard_abstention": True,
                "closed_candidate_exact_frozen_baseline": True,
                "raw_path_is_unchanged_v171_source": True,
                "quality_gates": {
                    name: layer.last_quality_audit()
                    for name, layer in self.layers.items()
                },
            }
        )
        return output

    def last_quality_probability_mean(self) -> torch.Tensor:
        return torch.stack(
            [layer.last_quality_probability_mean() for layer in self.layers.values()]
        ).mean()


class MTU3DPTV3EarlyQualityGroundV178System(
    MTU3DPTV3EarlyTokenGroundV171System
):
    """Frozen PTv3/MTU3D with candidate-relative early quality gating."""

    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        quality_hidden_dim: int = 32,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        self.point_memory_adapter = MTU3DEarlyCandidateQualityGroundV178(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=len(V170_LOCAL_SHELLS),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            quality_hidden_dim=quality_hidden_dim,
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
    def _mark_v178(output: Dict[str, Any]) -> Dict[str, Any]:
        output["ptv3_gate_mode"] = (
            "candidate_relative_hard_quality_gate_inside_three_pre_spatial_layers"
        )
        output["ptv3_early_quality_gate_enabled"] = True
        output["ptv3_post_logit_residual_enabled"] = False
        return output

    def forward_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v178(super().forward_from_point_cache(*args, **kwargs))

    def forward_public_from_point_cache(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v178(
            super().forward_public_from_point_cache(*args, **kwargs)
        )

    def forward_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v178(super().forward_from_local_memory(*args, **kwargs))

    def forward_public_from_local_memory(self, *args, **kwargs) -> Dict[str, Any]:
        return self._mark_v178(
            super().forward_public_from_local_memory(*args, **kwargs)
        )


def load_v171_source_into_v178(
    system: MTU3DPTV3EarlyQualityGroundV178System,
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    """Load every v171 trainable source tensor and no v178 quality tensor."""

    named = dict(system.named_parameters())
    quality_fragments = (".quality_down.", ".quality_up.")
    expected = {
        name
        for name in named
        if name.startswith("point_memory_adapter.")
        and not any(fragment in name for fragment in quality_fragments)
    }
    provided = set(state_dict)
    if provided != expected:
        raise RuntimeError(
            "v178 frozen v171 source topology drifted: "
            f"missing={sorted(expected - provided)}, "
            f"unexpected={sorted(provided - expected)}"
        )
    with torch.no_grad():
        for name in sorted(expected):
            value = torch.as_tensor(state_dict[name])
            if value.shape != named[name].shape:
                raise RuntimeError(f"v178 source tensor shape drifted: {name}")
            named[name].copy_(
                value.to(device=named[name].device, dtype=named[name].dtype)
            )
    return {
        "schema": "nav3r-v178-v171-source-load/v1",
        "parameter_count": len(expected),
        "source_parameter_names": sorted(expected),
        "quality_parameter_names_loaded": [],
        "complete": True,
    }
