"""Selective candidate-class PTv3 evidence fusion for ObjectNav v169.

V140 contains many genuine MTU3D rescues, but applying its ranking everywhere
also causes more harms than a strong frozen baseline can tolerate.  V169 keeps
MTU3D's object/frontier decision bit-for-bit fixed, learns a candidate-local
point expert inside only that selected class, and uses a decision-level hard
advantage gate.  An abstaining public gate returns the exact point-free
baseline rather than a merely small residual.

The point expert reads frozen high-resolution PTv3 tokens, their relative
geometry and same-source semantics through the v166 candidate-local attention
path.  PTv3, v140 and MTU3D remain frozen.  All candidate evidence is
multiplicatively sourced from non-zero PTv3 features, so PTv3-zero is an exact
baseline for arbitrary trained bridge weights.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_joint_action_fusion_v166 import (
    MTU3DPTV3JointActionFusionV166System,
    V140MTU3DJointActionFusionV166,
    _masked_standardize,
    _masked_top2_margin,
    online_mtu3d_candidate_class_mask,
)
from .ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V169_ADAPTER_SCHEMA = (
    "nav3r-candidate-local-ptv3-selective-product-of-experts/v169"
)


def _masked_log_softmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape != mask.shape:
        raise ValueError("v169 score/mask shapes differ")
    if bool((~mask.any(dim=-1)).any()):
        raise ValueError("v169 masked log-softmax received an empty row")
    logits = torch.where(
        mask,
        torch.nan_to_num(values),
        values.new_full((), -torch.inf),
    )
    result = F.log_softmax(logits.float(), dim=-1).to(values.dtype)
    return torch.where(mask, result, torch.zeros_like(result))


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape[:2] != mask.shape:
        raise ValueError("v169 pooled value/mask shapes differ")
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(values.dtype)
    return (values * mask.unsqueeze(-1).to(values.dtype)).sum(dim=1) / count


def _masked_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.shape[:2] != mask.shape:
        raise ValueError("v169 pooled value/mask shapes differ")
    selected = values.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(dim=1)
    return torch.nan_to_num(selected)


class V140SelectiveProductOfExpertsV169(V140MTU3DJointActionFusionV166):
    """Candidate-local expert plus exact hard abstention gate."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3GeometricShellRankerV140,
        *,
        query_dim: int = 768,
        hidden_rank: int = 64,
        geometry_rank: int = 8,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__(
            ranker,
            query_dim=query_dim,
            hidden_rank=hidden_rank,
            geometry_rank=geometry_rank,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )
        # context + query*context + point/base/geometry/quality/strength scalars
        self.expert_down = nn.Linear(
            2 * self.hidden_rank + 5,
            self.hidden_rank,
            bias=False,
        )
        self.expert_up = nn.Linear(self.hidden_rank, 1, bias=False)
        # pooled mean/max expert tokens plus eight deployment-visible scalars
        self.advantage_down = nn.Linear(
            2 * self.hidden_rank + 8,
            self.hidden_rank,
            bias=True,
        )
        self.advantage_up = nn.Linear(self.hidden_rank, 1, bias=True)
        # Raw inference starts as a genuine frozen MTU3D x frozen-v140
        # product of experts.  The learned local expert is only a bounded
        # calibration correction, so its evolving state cannot redefine the
        # rescue/harm supervision used by the reliability gate.
        nn.init.zeros_(self.expert_up.weight)
        self.expert_correction_scale = 0.25
        nn.init.normal_(self.advantage_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.advantage_up.weight)
        nn.init.constant_(self.advantage_up.bias, -4.0)
        # Public scale starts at 0.25, but the initial hard gate is exactly 0.
        self.evidence_scale_raw = nn.Parameter(torch.tensor(-1.9459101490553132))
        self._last_forward_audit: Dict[str, Any] = {}

    @staticmethod
    def _point_strength(point_memory: Mapping[str, Any]) -> torch.Tensor:
        features = torch.nan_to_num(
            torch.as_tensor(point_memory["local_backbone_features"])
        ).float()
        mask = point_memory["local_point_mask"].bool()
        if features.shape[:-1] != mask.shape:
            raise ValueError("v169 PTv3 feature/mask shapes differ")
        token_energy = features.square().mean(dim=-1).sqrt()
        mean_energy = (
            token_energy * mask.float()
        ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1).float()
        return torch.tanh(mean_energy)

    def forward(
        self,
        baseline_output: Mapping[str, Any],
        point_memory: Mapping[str, Any],
    ) -> Dict[str, Any]:
        required = {
            "ground_logits",
            "decision_logits",
            "mtu3d_query_features",
        }
        if not required.issubset(baseline_output):
            raise KeyError("v169 baseline lacks MTU3D logits/query features")
        for key in ("goal_category_index", "candidate_is_object", "decision_index"):
            if key not in point_memory:
                raise KeyError(f"v169 point memory lacks {key}")
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v169 gate mode: {gate_mode}")

        # V140 and the PTv3 backbone are fixed sources.  The new bridge alone
        # learns to interpret their local evidence.
        with torch.no_grad():
            ranked = self.ranker(
                point_memory,
                point_memory["goal_category_index"],
                return_attention=True,
            )
        valid = point_memory["query_valid"].bool()
        baseline_logits = baseline_output["ground_logits"]
        if baseline_logits.shape != valid.shape:
            raise ValueError("v169 baseline candidates do not match point memory")
        source_logits = ranked["logits"].to(baseline_logits.dtype)
        geometry_logits = ranked["geometry_score_residual"].to(
            baseline_logits.dtype
        )
        active_class, online_decision_prediction = (
            online_mtu3d_candidate_class_mask(
                baseline_output["decision_logits"],
                point_memory["candidate_is_object"],
                valid,
                point_memory["decision_index"],
            )
        )

        context, context_active = self._query_point_context(
            baseline_output["mtu3d_query_features"], point_memory
        )
        dtype = self.expert_down.weight.dtype
        query_hidden = self.query_down(
            self.query_norm(
                baseline_output["mtu3d_query_features"].detach().to(dtype)
            )
        )
        interaction = query_hidden * context
        source_log_probability = _masked_log_softmax(
            source_logits, active_class
        )
        baseline_log_probability = _masked_log_softmax(
            baseline_logits, active_class
        )
        geometry_z = _masked_standardize(geometry_logits, active_class)
        quality = self._quality(point_memory).to(
            device=baseline_logits.device, dtype=dtype
        )
        point_strength = self._point_strength(point_memory).to(
            device=baseline_logits.device, dtype=dtype
        )
        signal = (
            point_strength
            * quality
            * context_active.to(dtype)
            * active_class.to(dtype)
        )
        expert_input = torch.cat(
            (
                context.to(dtype),
                interaction.to(dtype),
                source_log_probability.unsqueeze(-1).to(dtype),
                baseline_log_probability.unsqueeze(-1).to(dtype),
                geometry_z.unsqueeze(-1).to(dtype),
                quality.unsqueeze(-1),
                point_strength.unsqueeze(-1),
            ),
            dim=-1,
        )
        expert_hidden = F.gelu(self.expert_down(expert_input))
        active_count = active_class.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
        source_center = (
            source_log_probability.to(dtype) * active_class.to(dtype)
        ).sum(dim=-1, keepdim=True) / active_count
        source_evidence = (
            (source_log_probability.to(dtype) - source_center)
            * active_class.to(dtype)
            * signal.gt(0).to(dtype)
        )
        expert_correction = (
            self.expert_correction_scale
            * torch.tanh(self.expert_up(expert_hidden).squeeze(-1))
            * signal
        )
        correction_center = (
            expert_correction * active_class.to(dtype)
        ).sum(dim=-1, keepdim=True) / active_count
        centered_correction = (
            (expert_correction - correction_center)
            * active_class.to(dtype)
            * signal.gt(0).to(dtype)
        )
        evidence = source_evidence + centered_correction

        # Reliability learns whether to trust a fixed expert state.  Detaching
        # here prevents the gate classifier from reshaping the expert merely
        # to make rescue/harm labels easy to separate.
        pooled_mean = _masked_mean(expert_hidden.detach(), active_class)
        pooled_max = _masked_max(expert_hidden.detach(), active_class)
        baseline_margin = torch.tanh(
            _masked_top2_margin(baseline_logits, active_class)
        )
        source_margin = torch.tanh(
            _masked_top2_margin(source_logits, active_class)
        )
        decision_valid = torch.ones_like(
            baseline_output["decision_logits"], dtype=torch.bool
        )
        decision_margin = torch.tanh(
            _masked_top2_margin(
                baseline_output["decision_logits"], decision_valid
            )
        )
        baseline_choice = baseline_logits.masked_fill(
            ~active_class, -torch.inf
        ).argmax(dim=-1)
        source_choice = source_logits.masked_fill(
            ~active_class, -torch.inf
        ).argmax(dim=-1)
        agreement = (baseline_choice == source_choice).to(dtype).unsqueeze(-1)
        valid_count = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
        active_fraction = active_count / valid_count
        mean_quality = (
            quality * active_class.to(dtype)
        ).sum(dim=-1, keepdim=True) / active_count
        mean_strength = (
            point_strength * active_class.to(dtype)
        ).sum(dim=-1, keepdim=True) / active_count
        signal_fraction = (
            signal.gt(0).to(dtype) * active_class.to(dtype)
        ).sum(dim=-1, keepdim=True) / active_count
        advantage_features = torch.cat(
            (
                pooled_mean,
                pooled_max,
                baseline_margin.to(dtype),
                source_margin.to(dtype),
                decision_margin.to(dtype),
                agreement,
                active_fraction,
                mean_quality,
                mean_strength,
                signal_fraction,
            ),
            dim=-1,
        )
        gate_logit = self.advantage_up(
            F.gelu(self.advantage_down(advantage_features))
        )
        gate_probability = torch.sigmoid(gate_logit)
        has_signal = signal_fraction.gt(0).to(dtype)
        hard_gate = gate_probability.ge(0.5).to(dtype) * has_signal
        if gate_mode == "raw":
            gate = has_signal
            scale = evidence.new_ones(())
        elif gate_mode == "off":
            gate = torch.zeros_like(hard_gate)
            scale = evidence.new_zeros(())
        else:
            if self.training:
                gate = hard_gate + gate_probability - gate_probability.detach()
                gate = gate * has_signal
            else:
                gate = hard_gate
            scale = 2.0 * torch.sigmoid(self.evidence_scale_raw).to(dtype)
        delta = scale * gate * evidence

        output = dict(baseline_output)
        fused_ground = baseline_logits + delta.to(baseline_logits.dtype)
        output["ground_logits"] = fused_ground
        output["og3d_logits"] = fused_ground
        output["decision_logits"] = baseline_output["decision_logits"]
        output["v169_source_ground_logits"] = source_logits
        output["v169_geometry_score_residual"] = geometry_logits
        output["v169_frozen_source_evidence"] = source_evidence
        output["v169_expert_correction"] = centered_correction
        output["v169_candidate_evidence"] = evidence
        output["v169_anchor_ground_logits"] = (
            baseline_logits + source_evidence.to(baseline_logits.dtype)
        )
        output["v169_gate_logit"] = gate_logit
        output["v169_gate_probability"] = gate_probability
        output["v169_hard_gate"] = hard_gate
        output["v169_online_candidate_class_mask"] = active_class
        output["v169_online_decision_prediction"] = online_decision_prediction
        output["v169_decision_logits_exact_baseline"] = torch.equal(
            output["decision_logits"], baseline_output["decision_logits"]
        )
        with torch.no_grad():
            absolute = delta.detach().abs()
            self._last_forward_audit = {
                "schema": "nav3r-v169-forward-audit/v1",
                "gate_mode": gate_mode,
                "public_evidence_scale": float(
                    (2.0 * torch.sigmoid(self.evidence_scale_raw)).detach().cpu()
                ),
                "gate_probability": float(
                    gate_probability.reshape(-1)[0].detach().cpu()
                ),
                "hard_gate_active": bool(
                    hard_gate.reshape(-1)[0].detach().cpu()
                ),
                "valid_candidate_count": int(valid.sum().detach().cpu()),
                "active_candidate_count": int(
                    active_class.sum().detach().cpu()
                ),
                "point_signal_candidate_count": int(
                    (signal > 0).sum().detach().cpu()
                ),
                "candidate_evidence_max_abs": float(
                    evidence.detach().abs().max().cpu()
                ),
                "frozen_source_evidence_max_abs": float(
                    source_evidence.detach().abs().max().cpu()
                ),
                "expert_correction_max_abs": float(
                    centered_correction.detach().abs().max().cpu()
                ),
                "ground_delta_max_abs": float(absolute.max().cpu()),
                "inactive_class_ground_delta_exact_zero": bool(
                    torch.equal(
                        delta.masked_select(~active_class),
                        torch.zeros_like(delta.masked_select(~active_class)),
                    )
                ),
                "decision_logits_exact_baseline": bool(
                    output["v169_decision_logits_exact_baseline"]
                ),
            }
        return output

    def public_fusion_scale(self) -> torch.Tensor:
        return 2.0 * torch.sigmoid(self.evidence_scale_raw)

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V169_ADAPTER_SCHEMA,
            "architecture": (
                "frozen_v140_high_resolution_candidate_local_selective_"
                "product_of_experts_hard_advantage_gate"
            ),
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "frozen_mtu3d_decision_logits": True,
            "candidate_scope": "frozen_mtu3d_selected_class_only",
            "candidate_score_calibration": "active_class_log_softmax",
            "frozen_v140_product_of_experts_anchor": True,
            "expert_correction_scale": self.expert_correction_scale,
            "gate_target_source": "frozen_v140_anchor_not_evolving_expert",
            "candidate_local_ptv3_context_used": True,
            "same_source_semantic_context_used": True,
            "relative_geometry_product_used": True,
            "decision_level_hard_abstention": True,
            "initial_public_gate_exact_zero": True,
            "inactive_candidate_class_modified": False,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "hidden_rank": self.hidden_rank,
            "last_forward_audit": self.last_forward_audit(),
        }


class MTU3DPTV3SelectiveProductOfExpertsV169System(
    MTU3DPTV3JointActionFusionV166System
):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        ranker: CandidateLocalPTV3GeometricShellRankerV140,
        ranker_checkpoint_sha256: str,
        point_feature_dim: int = 1088,
        semantic_feature_dim: Optional[int] = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
        hidden_rank: int = 64,
        geometry_rank: int = 8,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            ranker=ranker,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
            hidden_rank=hidden_rank,
            geometry_rank=geometry_rank,
        )
        self.point_memory_adapter = V140SelectiveProductOfExpertsV169(
            ranker,
            query_dim=768,
            hidden_rank=hidden_rank,
            geometry_rank=geometry_rank,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )


def configure_frozen_v169_training(
    system: MTU3DPTV3SelectiveProductOfExpertsV169System,
) -> Dict[str, Any]:
    """Freeze MTU3D, PTv3 and v140; train only local expert/reliability layers."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    adapter = system.point_memory_adapter
    trainable_modules = (
        adapter.query_down,
        adapter.point_key,
        adapter.semantic_key,
        adapter.geometry_key,
        adapter.geometry_point_down,
        adapter.geometry_value_up,
        adapter.expert_down,
        adapter.expert_up,
        adapter.advantage_down,
        adapter.advantage_up,
    )
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    adapter.evidence_scale_raw.requires_grad = True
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
        raise RuntimeError("v169 frozen backbone or v140 became trainable")
    if not trainable or not all(
        name.startswith("point_memory_adapter.") for name in trainable
    ):
        raise RuntimeError("v169 exposes unexpected trainable parameters")
    return {
        "policy": (
            "frozen_sonata_mtu3d_v140_candidate_local_expert_and_"
            "hard_advantage_gate_only"
        ),
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": adapter.audit(),
    }
