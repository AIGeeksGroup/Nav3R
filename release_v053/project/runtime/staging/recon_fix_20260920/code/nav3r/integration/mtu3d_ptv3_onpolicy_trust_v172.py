"""V172: frozen v171 early PTv3 tokens with an on-policy trust region.

V171 proved that candidate-owned high-resolution PTv3 tokens can affect the
early MTU3D Spatial Reasoning Transformer, but its unbounded closed-loop
candidate changes caused covariate shift on the larger ObjectNav panel.  V172
keeps that early token path frozen and learns only a deployment-visible,
decision-level abstention gate plus a bounded scale from official-HM3D-train
on-policy states collected by frozen v171.

The gate never creates point evidence: it can only attenuate the difference
between the frozen-v171 early-token output and the same-forward frozen MTU3D
baseline.  Therefore no points, PTv3-zero, a closed hard gate, or gate mode
``off`` is an exact baseline.  Object/frontier decision logits remain bitwise
identical to the baseline and only the deployed candidate class can change.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, MutableMapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory import _clone_tensor_container
from .mtu3d_ptv3_early_token_ground_v171 import (
    MTU3DEarlyCandidateTokenGroundV171,
    MTU3DPTV3EarlyTokenGroundV171System,
)
from .mtu3d_ptv3_early_token_srt_v170 import V170_LOCAL_SHELLS
from .mtu3d_ptv3_ground_score_residual_v161 import (
    _masked_top2_margin,
    online_mtu3d_candidate_class_mask,
)


V172_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-onpolicy-trust-adapter/v172"
V172_ADVANTAGE_PROBE_FEATURE_NAMES = (
    "tanh_baseline_margin",
    "tanh_early_margin",
    "baseline_early_choice_agreement",
    "tanh_delta_rms",
    "tanh_delta_max",
    "active_evidence_fraction",
    "active_mean_confidence",
    "active_mean_semantic_fraction",
    "tanh_active_candidate_count_over_32",
    "tanh_baseline_choice_logit",
    "tanh_early_choice_logit",
    "tanh_delta_at_baseline_choice",
    "tanh_delta_at_early_choice",
    "point_fraction_at_baseline_choice",
    "point_fraction_at_early_choice",
    "confidence_at_baseline_choice",
    "confidence_at_early_choice",
    "semantic_fraction_at_baseline_choice",
    "semantic_fraction_at_early_choice",
)


def load_frozen_v171_early_token_source(
    system: "MTU3DPTV3OnPolicyTrustV172System",
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, Any]:
    """Load exactly the trainable v171 early-token parameters into v172.

    V171 checkpoints intentionally contain only trainable parameters and use
    names rooted at ``point_memory_adapter``.  V172 adds three trust-layer
    parameter groups, so a permissive module ``load_state_dict`` would make a
    missing or partially copied early source hard to detect.  This loader
    instead requires exact equality with every non-trust adapter parameter.
    """

    named = dict(system.named_parameters())
    trust_prefixes = (
        "point_memory_adapter.trust_down.",
        "point_memory_adapter.trust_up.",
        "point_memory_adapter.trust_scale_raw",
    )
    expected = {
        name
        for name in named
        if name.startswith("point_memory_adapter.")
        and not name.startswith(trust_prefixes)
    }
    provided = set(state_dict)
    if provided != expected:
        raise RuntimeError(
            "v172 frozen v171 source parameter topology drifted: "
            f"missing={sorted(expected - provided)}, "
            f"unexpected={sorted(provided - expected)}"
        )
    with torch.no_grad():
        for name in sorted(expected):
            value = torch.as_tensor(state_dict[name])
            if value.shape != named[name].shape:
                raise RuntimeError(f"v172 source tensor shape drifted: {name}")
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
    return {
        "schema": "nav3r-v172-frozen-v171-source-load/v1",
        "parameter_count": len(expected),
        "source_parameter_names": sorted(expected),
        "trust_parameter_names_loaded": [],
        "complete": True,
    }


class MTU3DEarlyTokenOnPolicyTrustV172(MTU3DEarlyCandidateTokenGroundV171):
    """Frozen early-token expert with hard abstention and bounded residual."""

    def __init__(
        self,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        shell_count: int = len(V170_LOCAL_SHELLS),
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        trust_hidden_dim: int = 32,
        residual_floor: float = 0.15,
        residual_margin_ratio: float = 0.50,
        residual_maximum: float = 0.75,
    ) -> None:
        super().__init__(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        if trust_hidden_dim < 1:
            raise ValueError("v172 trust hidden dimension must be positive")
        if not (0 < residual_floor <= residual_maximum):
            raise ValueError("v172 residual floor/maximum are invalid")
        if residual_margin_ratio < 0:
            raise ValueError("v172 residual margin ratio must be non-negative")
        self.trust_hidden_dim = int(trust_hidden_dim)
        self.residual_floor = float(residual_floor)
        self.residual_margin_ratio = float(residual_margin_ratio)
        self.residual_maximum = float(residual_maximum)
        # Eight deployment-visible decision statistics.  The output starts as
        # exact abstention while retaining a non-zero sigmoid gradient.
        self.trust_down = nn.Linear(8, self.trust_hidden_dim, bias=True)
        self.trust_up = nn.Linear(self.trust_hidden_dim, 1, bias=True)
        nn.init.zeros_(self.trust_up.weight)
        nn.init.constant_(self.trust_up.bias, -4.0)
        # Initial public scale is 0.25 once the hard gate opens.
        self.trust_scale_raw = nn.Parameter(torch.tensor(math.log(1.0 / 3.0)))
        self._last_trust_audit: Dict[str, Any] = {}

    @staticmethod
    def _mean_local_confidence(memory: Mapping[str, Any]) -> torch.Tensor:
        valid = memory["query_valid"].bool()
        points = memory["local_point_mask"].bool()
        confidence = memory.get("local_confidence")
        if confidence is None:
            value = points.float()
        else:
            value = torch.nan_to_num(
                torch.as_tensor(confidence, device=points.device).float()
            )
            if value.ndim == points.ndim + 1 and value.shape[-1] == 1:
                value = value.squeeze(-1)
            if value.shape != points.shape:
                raise ValueError("v172 local confidence shape drifted")
            value = value.clamp(0.0, 1.0)
        per_candidate = (value * points.float()).sum(dim=-1) / points.sum(
            dim=-1
        ).clamp_min(1).float()
        return per_candidate * valid.float()

    @staticmethod
    def _semantic_fraction(memory: Mapping[str, Any]) -> torch.Tensor:
        points = memory["local_point_mask"].bool()
        semantic = torch.as_tensor(
            memory.get("local_semantic_mask", points),
            device=points.device,
            dtype=torch.bool,
        ) & points
        return semantic.sum(dim=-1).float() / points.sum(dim=-1).clamp_min(1).float()

    def apply_trust_region(
        self,
        baseline_output: Mapping[str, Any],
        early_output: Mapping[str, Any],
        point_memory: Mapping[str, Any],
        *,
        gate_mode: str,
    ) -> Dict[str, Any]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v172 gate mode: {gate_mode}")
        required = {"ground_logits", "decision_logits"}
        if not required.issubset(baseline_output) or not required.issubset(
            early_output
        ):
            raise KeyError("v172 requires baseline and early ground/decision logits")
        for key in (
            "query_valid",
            "candidate_is_object",
            "decision_index",
            "local_point_mask",
        ):
            if key not in point_memory:
                raise KeyError(f"v172 point memory lacks {key}")

        baseline_logits = baseline_output["ground_logits"]
        early_logits = early_output["ground_logits"].to(baseline_logits.dtype)
        valid = point_memory["query_valid"].bool()
        if baseline_logits.shape != valid.shape or early_logits.shape != valid.shape:
            raise ValueError("v172 candidate/logit topology drifted")
        active, online_decision = online_mtu3d_candidate_class_mask(
            baseline_output["decision_logits"],
            point_memory["candidate_is_object"],
            valid,
            point_memory["decision_index"],
        )
        active_float = active.to(baseline_logits.dtype)
        active_count = active.sum(dim=-1, keepdim=True).clamp_min(1).to(
            baseline_logits.dtype
        )
        raw_delta = (early_logits - baseline_logits) * active_float
        centered_delta = raw_delta - (
            raw_delta.sum(dim=-1, keepdim=True) / active_count
        ) * active_float

        baseline_margin = _masked_top2_margin(baseline_logits, active)
        early_margin = _masked_top2_margin(early_logits, active)
        baseline_choice = baseline_logits.masked_fill(~active, -torch.inf).argmax(-1)
        early_choice = early_logits.masked_fill(~active, -torch.inf).argmax(-1)
        agreement = (baseline_choice == early_choice).float().unsqueeze(-1)
        delta_rms = (
            centered_delta.square().sum(dim=-1, keepdim=True) / active_count
        ).sqrt()
        delta_max = centered_delta.abs().amax(dim=-1, keepdim=True)
        has_evidence = point_memory["local_point_mask"].bool().any(dim=-1) & valid
        evidence_fraction = (
            (has_evidence & active).sum(dim=-1, keepdim=True).float()
            / active_count.float()
        )
        candidate_confidence = self._mean_local_confidence(point_memory)
        confidence = (candidate_confidence * active.float()).sum(
            dim=-1, keepdim=True
        ) / active_count.float()
        candidate_semantic = self._semantic_fraction(point_memory)
        semantic = (candidate_semantic * active.float()).sum(
            dim=-1, keepdim=True
        ) / active_count.float()
        trust_features = torch.cat(
            (
                torch.tanh(baseline_margin),
                torch.tanh(early_margin),
                agreement,
                torch.tanh(delta_rms),
                torch.tanh(delta_max),
                evidence_fraction,
                confidence,
                semantic,
            ),
            dim=-1,
        )
        point_fraction = point_memory["local_point_mask"].bool().float().mean(-1)

        def gather_candidate(values: torch.Tensor, choice: torch.Tensor) -> torch.Tensor:
            return values.gather(1, choice.reshape(-1, 1))

        advantage_probe_features = torch.cat(
            (
                trust_features,
                torch.tanh(active_count.float() / 32.0),
                torch.tanh(gather_candidate(baseline_logits, baseline_choice)),
                torch.tanh(gather_candidate(early_logits, early_choice)),
                torch.tanh(gather_candidate(centered_delta, baseline_choice)),
                torch.tanh(gather_candidate(centered_delta, early_choice)),
                gather_candidate(point_fraction, baseline_choice),
                gather_candidate(point_fraction, early_choice),
                gather_candidate(candidate_confidence, baseline_choice),
                gather_candidate(candidate_confidence, early_choice),
                gather_candidate(candidate_semantic, baseline_choice),
                gather_candidate(candidate_semantic, early_choice),
            ),
            dim=-1,
        )
        if advantage_probe_features.shape[-1] != len(
            V172_ADVANTAGE_PROBE_FEATURE_NAMES
        ):
            raise RuntimeError("v172 advantage probe feature topology drifted")
        dtype = self.trust_down.weight.dtype
        trust_logit = self.trust_up(
            F.gelu(self.trust_down(trust_features.to(dtype)))
        )
        trust_probability = torch.sigmoid(trust_logit)
        has_active_signal = (
            evidence_fraction.gt(0) & delta_max.gt(1.0e-8)
        ).to(dtype)
        hard_gate = trust_probability.ge(0.5).to(dtype) * has_active_signal
        if gate_mode == "raw":
            trust_gate = has_active_signal
            scale = centered_delta.new_ones(())
        elif gate_mode == "off":
            trust_gate = torch.zeros_like(hard_gate)
            scale = centered_delta.new_zeros(())
        else:
            if self.training:
                trust_gate = hard_gate + trust_probability - trust_probability.detach()
                trust_gate = trust_gate * has_active_signal
            else:
                trust_gate = hard_gate
            scale = torch.sigmoid(self.trust_scale_raw).to(dtype)

        cap = (
            self.residual_floor
            + self.residual_margin_ratio * baseline_margin.detach().clamp_min(0)
        ).clamp(max=self.residual_maximum)
        bounded_delta = cap * torch.tanh(centered_delta / cap.clamp_min(1.0e-6))
        bounded_delta = bounded_delta * active_float
        delta = (
            scale.to(dtype)
            * trust_gate
            * bounded_delta.to(dtype)
        ).to(baseline_logits.dtype)

        output = dict(early_output)
        fused = baseline_logits + delta
        output["ground_logits"] = fused
        output["og3d_logits"] = fused
        output["decision_logits"] = baseline_output["decision_logits"]
        output["v172_early_source_ground_logits"] = early_logits
        output["v172_centered_early_delta"] = centered_delta
        output["v172_bounded_early_delta"] = bounded_delta
        output["v172_trust_logit"] = trust_logit
        output["v172_trust_probability"] = trust_probability
        output["v172_hard_gate"] = hard_gate
        output["v172_trust_cap"] = cap
        output["v172_trust_features"] = trust_features
        output["v172_advantage_probe_features"] = advantage_probe_features
        output["v172_advantage_probe_feature_names"] = (
            V172_ADVANTAGE_PROBE_FEATURE_NAMES
        )
        output["v172_online_candidate_class_mask"] = active
        output["v172_online_decision_prediction"] = online_decision
        output["v172_decision_logits_exact_baseline"] = torch.equal(
            output["decision_logits"], baseline_output["decision_logits"]
        )
        output["ptv3_post_logit_residual_enabled"] = True
        output["ptv3_post_logit_residual_role"] = (
            "bounded_abstaining_trust_region_over_frozen_early_token_source"
        )
        with torch.no_grad():
            self._last_trust_audit = {
                "schema": "nav3r-v172-forward-audit/v1",
                "gate_mode": gate_mode,
                "trust_probability": float(trust_probability.flatten()[0].cpu()),
                "hard_gate_active": bool(hard_gate.flatten()[0].cpu()),
                "public_scale": float(torch.sigmoid(self.trust_scale_raw).cpu()),
                "raw_delta_max_abs": float(centered_delta.abs().max().cpu()),
                "bounded_delta_max_abs": float(bounded_delta.abs().max().cpu()),
                "applied_delta_max_abs": float(delta.abs().max().cpu()),
                "trust_cap_max": float(cap.max().cpu()),
                "inactive_class_ground_delta_exact_zero": bool(
                    torch.equal(
                        delta.masked_select(~active),
                        torch.zeros_like(delta.masked_select(~active)),
                    )
                ),
                "decision_logits_exact_baseline": bool(
                    output["v172_decision_logits_exact_baseline"]
                ),
            }
        return output

    def public_trust_scale(self) -> torch.Tensor:
        return torch.sigmoid(self.trust_scale_raw)

    def audit(self) -> Dict[str, Any]:
        output = super().audit()
        output.update(
            {
                "schema": V172_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_v171_early_ptv3_tokens_with_onpolicy_hard_"
                    "abstention_and_margin_bounded_trust_region"
                ),
                "v171_early_token_source_frozen": all(
                    not parameter.requires_grad for layer in self.layers.values()
                    for parameter in layer.parameters()
                ),
                "training_state_distribution": "frozen_v171_onpolicy_official_hm3d_train",
                "decision_level_hard_abstention": True,
                "active_candidate_class_only": True,
                "post_logit_residual_used": True,
                "post_logit_residual_role": (
                    "bounded_abstaining_trust_region_over_frozen_early_token_source"
                ),
                "residual_floor": self.residual_floor,
                "residual_margin_ratio": self.residual_margin_ratio,
                "residual_maximum": self.residual_maximum,
                "initial_public_gate_exact_zero": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "decision_logits_exact_baseline": True,
                "goal_coordinates_used": False,
                "last_trust_forward": dict(self._last_trust_audit),
            }
        )
        return output


class MTU3DPTV3OnPolicyTrustV172System(MTU3DPTV3EarlyTokenGroundV171System):
    """Run frozen v171 early tokens, then apply the v172 trust region."""

    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        lora_rank: int = 8,
        lora_alpha: float = 8.0,
        trust_hidden_dim: int = 32,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
        )
        self.point_memory_adapter = MTU3DEarlyTokenOnPolicyTrustV172(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            shell_count=len(V170_LOCAL_SHELLS),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            trust_hidden_dim=trust_hidden_dim,
        )

    @staticmethod
    def _prepare_trust_memory(
        data_dict: Mapping[str, Any], point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        memory = _clone_tensor_container(dict(point_memory))
        memory["candidate_is_object"] = data_dict["real_obj_pad_masks"].bool()
        if "decision_index" not in memory:
            if "nav3r_decision_index" not in data_dict:
                raise KeyError("v172 batch lacks online decision index")
            memory["decision_index"] = data_dict["nav3r_decision_index"]
        return memory

    def forward_public_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        # The frozen v171 source always uses its learned public early gates.
        early = super().forward_public_from_local_memory(
            data_dict,
            local_memory,
            baseline_output=baseline_output,
            gate_mode="public",
        )
        # The early SRT branch is evaluated by the frozen raw MTU3D model,
        # whereas ``baseline_output`` may already contain the frozen v132
        # point-free task residual.  Put both branches on the same score scale
        # before computing the point-only delta.  The residual is shared and
        # never recomputed from a point-modified query.
        task_ground_delta = baseline_output.get("mtu3d_task_ground_delta")
        if torch.is_tensor(task_ground_delta):
            early = dict(early)
            early["ground_logits"] = (
                early["ground_logits"] + task_ground_delta
            )
            early["og3d_logits"] = early["ground_logits"]
            early["v172_shared_task_ground_delta_applied_once"] = True
        output = self.point_memory_adapter.apply_trust_region(
            baseline_output,
            early,
            self._prepare_trust_memory(data_dict, local_memory),
            gate_mode=gate_mode,
        )
        output["ptv3_gate_mode"] = gate_mode
        output["ptv3_fusion_scale"] = self.public_fusion_scale()
        return output

    def forward_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        raw = self.forward_public_from_local_memory(
            data_dict,
            local_memory,
            baseline_output=baseline_output,
            gate_mode="raw",
        )
        output = self.forward_public_from_local_memory(
            data_dict,
            local_memory,
            baseline_output=baseline_output,
            gate_mode="public",
        )
        for key in self.LOGIT_KEYS:
            if key in raw:
                output[f"ptv3_raw_{key}"] = raw[key]
        return output

    def forward_public_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        local = self.prepare_local_memory(data_dict, point_cache)
        return self.forward_public_from_local_memory(
            data_dict,
            local,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        local = self.prepare_local_memory(data_dict, point_cache)
        return self.forward_from_local_memory(
            data_dict,
            local,
            baseline_output=baseline_output,
        )

    def public_fusion_scale(self) -> torch.Tensor:
        early = super().public_fusion_scale()
        return early * self.point_memory_adapter.public_trust_scale()


def configure_frozen_v172_training(
    system: MTU3DPTV3OnPolicyTrustV172System,
) -> Dict[str, Any]:
    """Freeze MTU3D, PTv3 and v171; train only the on-policy trust layer."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    adapter = system.point_memory_adapter
    for module in (adapter.trust_down, adapter.trust_up):
        for parameter in module.parameters():
            parameter.requires_grad = True
    adapter.trust_scale_raw.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters()
        if parameter.requires_grad
    ]
    expected_prefixes = (
        "point_memory_adapter.trust_down.",
        "point_memory_adapter.trust_up.",
        "point_memory_adapter.trust_scale_raw",
    )
    if not trainable or any(
        not name.startswith(expected_prefixes) for name in trainable
    ):
        raise RuntimeError("v172 exposes parameters outside the trust layer")
    if any(
        parameter.requires_grad
        for layer in adapter.layers.values()
        for parameter in layer.parameters()
    ):
        raise RuntimeError("v172 frozen v171 early-token source became trainable")
    return {
        "policy": "frozen_mtu3d_ptv3_v171_early_tokens_onpolicy_trust_only",
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": adapter.audit(),
    }
