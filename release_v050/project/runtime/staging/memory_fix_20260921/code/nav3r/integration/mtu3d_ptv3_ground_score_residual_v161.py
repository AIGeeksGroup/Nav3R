"""Conservative frozen-v140 ground-score residual for frozen MTU3D.

V159 showed that asking a frozen MTU3D layer/head to reconstruct v140's
non-linear ranking from intermediate contexts loses the coordinate-specific
signal.  V161 therefore consumes v140's *final per-candidate* logits and its
explicit geometry score residual.  It modifies only MTU3D ground logits;
object/frontier decision logits are copied bit-for-bit from the point-free
baseline.

The public global scale is initialized at exactly zero.  In addition, every
score value is multiplicatively sourced from frozen PTv3-derived v140 outputs,
so PTv3-zero remains an exact baseline for arbitrary trained parameters.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory import _clone_tensor_container
from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .mtu3d_ptv3_geometric_shell_fusion_v159 import V140_AUDIT_SCHEMA


V161_ADAPTER_SCHEMA = (
    "nav3r-candidate-local-v140-ground-score-residual-adapter/v161"
)


def _masked_standardize(
    values: torch.Tensor,
    valid: torch.Tensor,
    *,
    epsilon: float = 1.0e-5,
) -> torch.Tensor:
    """Per-decision zero-centre/RMS-scale valid candidate scores."""

    if values.shape != valid.shape:
        raise ValueError("v161 score and validity tensors must have equal shapes")
    clean = torch.where(valid, torch.nan_to_num(values), torch.zeros_like(values))
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(clean.dtype)
    mean = clean.sum(dim=-1, keepdim=True) / count
    centered = torch.where(valid, clean - mean, torch.zeros_like(clean))
    rms = (
        centered.square().sum(dim=-1, keepdim=True) / count
    ).sqrt().clamp_min(float(epsilon))
    return torch.where(valid, centered / rms, torch.zeros_like(centered))


def _masked_top2_margin(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if values.shape != valid.shape:
        raise ValueError("v161 margin score and mask shapes differ")
    finite = torch.where(valid, torch.nan_to_num(values), values.new_full((), -torch.inf))
    top = torch.topk(finite, k=min(2, finite.shape[-1]), dim=-1).values
    if top.shape[-1] < 2:
        return values.new_zeros(values.shape[0], 1)
    margin = top[..., 0] - top[..., 1]
    return torch.nan_to_num(margin).unsqueeze(-1)


def online_mtu3d_candidate_class_mask(
    decision_logits: torch.Tensor,
    candidate_is_object: torch.Tensor,
    candidate_valid: torch.Tensor,
    decision_index: torch.Tensor,
    *,
    minimum_object_decision_index: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce MTU3D HM3D-online's deployed object/frontier branch.

    HM3D-online forces frontier exploration through decision index 3, then
    chooses the object branch when the frontier probability is at most 0.5.
    Candidate availability overrides that threshold exactly as in
    ``third_party/MTU3D/hm3d-online/data_utils.py``.  No teacher label is read.
    """

    valid = candidate_valid.bool()
    is_object = candidate_is_object.bool()
    if valid.shape != is_object.shape:
        raise ValueError("v161 candidate validity/topology shapes differ")
    if decision_logits.ndim != 2 or decision_logits.shape[-1] != 2:
        raise ValueError("v161 expects two MTU3D decision logits")
    index = torch.as_tensor(
        decision_index, device=decision_logits.device, dtype=torch.long
    ).reshape(-1)
    if index.numel() == 1 and decision_logits.shape[0] != 1:
        index = index.expand(decision_logits.shape[0])
    if index.shape[0] != decision_logits.shape[0]:
        raise ValueError("v161 decision index batch shape drifted")
    object_count = (valid & is_object).sum(dim=-1)
    frontier_count = (valid & ~is_object).sum(dim=-1)
    if bool(((object_count + frontier_count) == 0).any()):
        raise ValueError("v161 online candidate class is empty")
    frontier_probability = decision_logits.softmax(dim=-1)[:, 0]
    choose_object = (object_count > 0) & (
        (
            (frontier_probability <= 0.5)
            & (index > int(minimum_object_decision_index))
        )
        | (frontier_count == 0)
    )
    active = valid & torch.where(
        choose_object[:, None], is_object, ~is_object
    )
    if bool((~active.any(dim=-1)).any()):
        raise RuntimeError("v161 deployed MTU3D candidate mask is empty")
    return active, choose_object.long()


class V140GroundScoreResidualV161(nn.Module):
    """Candidate-wise residual sourced from frozen v140 final scores."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3GeometricShellRankerV140,
        *,
        hidden_rank: int = 16,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if ranker.audit().get("schema") != V140_AUDIT_SCHEMA:
            raise ValueError("v161 requires an audited v140 ranker")
        if hidden_rank < 1:
            raise ValueError("v161 hidden rank must be positive")
        if not ranker_checkpoint_sha256:
            raise ValueError("v161 requires the frozen v140 checkpoint identity")
        self.ranker = ranker
        self.hidden_rank = int(hidden_rank)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()

        # Two content values: normalized final v140 score and normalized
        # geometry-only residual.  This path is bias-free so zero PTv3 content
        # cannot manufacture a candidate residual.
        self.content_down = nn.Linear(2, self.hidden_rank, bias=False)
        self.condition_down = nn.Linear(4, self.hidden_rank, bias=False)
        self.score_up = nn.Linear(self.hidden_rank, 1, bias=False)
        self.gate_down = nn.Linear(4, self.hidden_rank, bias=False)
        self.gate_up = nn.Linear(self.hidden_rank, 1, bias=False)
        nn.init.normal_(self.score_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate_up.weight)
        # tanh(0) is an exact baseline and still has non-zero derivative.
        self.scale_raw = nn.Parameter(torch.zeros(()))
        self._last_forward_audit: Dict[str, Any] = {}

    def train(self, mode: bool = True) -> "V140GroundScoreResidualV161":
        super().train(mode)
        self.ranker.eval()
        return self

    @staticmethod
    def _quality(point_memory: Mapping[str, Any]) -> torch.Tensor:
        valid = point_memory["query_valid"].bool()
        point_mask = point_memory["local_point_mask"].bool()
        active = valid & point_mask.any(dim=-1)
        confidence = point_memory.get("local_confidence")
        if confidence is None:
            confidence_value = point_mask.float()
        else:
            confidence_value = torch.nan_to_num(
                torch.as_tensor(confidence, device=valid.device).float()
            )
            if confidence_value.ndim == point_mask.ndim + 1:
                confidence_value = confidence_value.squeeze(-1)
            if confidence_value.shape != point_mask.shape:
                raise ValueError("v161 local confidence shape drifted")
            confidence_value = confidence_value.clamp(0.0, 1.0)
        mean_confidence = (
            confidence_value * point_mask.float()
        ).sum(dim=-1) / point_mask.sum(dim=-1).clamp_min(1).float()
        evidence_fraction = point_mask.float().mean(dim=-1).sqrt()
        return (
            (0.5 + 0.5 * mean_confidence)
            * evidence_fraction
            * active.float()
        )

    def forward(
        self,
        baseline_output: Mapping[str, Any],
        point_memory: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if "ground_logits" not in baseline_output or "decision_logits" not in baseline_output:
            raise KeyError("v161 baseline lacks MTU3D ground/decision logits")
        if "goal_category_index" not in point_memory:
            raise KeyError("v161 point memory lacks official goal category index")
        if "candidate_is_object" not in point_memory:
            raise KeyError("v161 point memory lacks candidate topology")
        if "decision_index" not in point_memory:
            raise KeyError("v161 point memory lacks online decision index")
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v161 gate mode: {gate_mode}")
        with torch.no_grad():
            ranked = self.ranker(
                point_memory,
                point_memory["goal_category_index"],
                return_attention=True,
            )
        valid = point_memory["query_valid"].bool()
        baseline_logits = baseline_output["ground_logits"]
        if baseline_logits.shape != valid.shape:
            raise ValueError("v161 baseline candidates do not match point memory")
        source_logits = ranked["logits"].to(baseline_logits.dtype)
        geometry_logits = ranked["geometry_score_residual"].to(
            baseline_logits.dtype
        )
        if source_logits.shape != valid.shape or geometry_logits.shape != valid.shape:
            raise ValueError("v161 v140 final score shapes drifted")

        active_class, online_decision_prediction = (
            online_mtu3d_candidate_class_mask(
                baseline_output["decision_logits"],
                point_memory["candidate_is_object"],
                valid,
                point_memory["decision_index"],
            )
        )
        # Calibrate on the complete visible candidate set, then apply the
        # residual only to the class used by the deployed controller.  A
        # two-candidate active class would otherwise collapse every score pair
        # to {-1,+1} and erase coordinate-dependent magnitude information.
        # Inactive logits themselves remain bit-for-bit frozen.
        source_z = _masked_standardize(source_logits, valid)
        geometry_z = _masked_standardize(geometry_logits, valid)
        baseline_z = _masked_standardize(baseline_logits, valid)
        quality = self._quality(point_memory).to(
            device=baseline_logits.device, dtype=baseline_logits.dtype
        )
        baseline_margin = torch.tanh(
            _masked_top2_margin(baseline_logits, valid)
        ).expand_as(baseline_logits)
        decision_valid = torch.ones_like(
            baseline_output["decision_logits"], dtype=torch.bool
        )
        decision_margin = torch.tanh(
            _masked_top2_margin(
                baseline_output["decision_logits"], decision_valid
            )
        ).expand_as(baseline_logits)

        content = torch.stack((source_z, geometry_z), dim=-1)
        condition = torch.stack(
            (baseline_z, quality, baseline_margin, decision_margin), dim=-1
        )
        dtype = self.content_down.weight.dtype
        content_hidden = F.gelu(self.content_down(content.to(dtype)))
        condition_hidden = torch.sigmoid(
            self.condition_down(condition.to(dtype))
        )
        score = torch.tanh(
            self.score_up(content_hidden * condition_hidden).squeeze(-1)
        )
        candidate_gate = torch.sigmoid(
            self.gate_up(F.gelu(self.gate_down(condition.to(dtype)))).squeeze(-1)
        )
        residual = score * candidate_gate
        residual = residual * quality.to(dtype) * active_class.to(dtype)
        if gate_mode == "raw":
            scale = residual.new_ones(())
        elif gate_mode == "off":
            scale = residual.new_zeros(())
        else:
            scale = torch.tanh(self.scale_raw).to(dtype)
        delta = scale * residual

        output = dict(baseline_output)
        fused = baseline_logits + delta.to(baseline_logits.dtype)
        output["ground_logits"] = fused
        output["og3d_logits"] = fused
        # Training diagnostics only.  These are frozen source outputs and are
        # never used as deployed MTU3D decision logits.
        output["v161_source_ground_logits"] = source_logits
        output["v161_geometry_score_residual"] = geometry_logits
        output["v161_candidate_residual"] = residual
        output["v161_candidate_gate"] = candidate_gate
        output["v161_online_candidate_class_mask"] = active_class
        output["v161_online_decision_prediction"] = online_decision_prediction
        output["v161_decision_logits_exact_baseline"] = torch.equal(
            output["decision_logits"], baseline_output["decision_logits"]
        )
        with torch.no_grad():
            absolute = delta.detach().abs()
            self._last_forward_audit = {
                "gate_mode": gate_mode,
                "public_scale": float(
                    torch.tanh(self.scale_raw).detach().cpu()
                ),
                "valid_candidate_count": int(valid.sum().detach().cpu()),
                "active_online_candidate_count": int(
                    active_class.sum().detach().cpu()
                ),
                "online_decision_prediction": int(
                    online_decision_prediction.reshape(-1)[0].detach().cpu()
                ),
                "inactive_class_ground_delta_exact_zero": bool(
                    torch.equal(
                        delta.masked_select(~active_class),
                        torch.zeros_like(delta.masked_select(~active_class)),
                    )
                ),
                "point_evidence_candidate_count": int(
                    (quality > 0).sum().detach().cpu()
                ),
                "source_logit_rms": float(
                    source_z[valid].float().square().mean().sqrt().cpu()
                ),
                "geometry_logit_rms": float(
                    geometry_z[valid].float().square().mean().sqrt().cpu()
                ),
                "candidate_gate_mean": float(
                    candidate_gate[valid].detach().float().mean().cpu()
                ),
                "ground_delta_max_abs": float(absolute.max().cpu()),
                "ground_delta_nonzero_fraction": float(
                    (absolute[valid] > 0).float().mean().cpu()
                ),
                "decision_logits_exact_baseline": bool(
                    output["v161_decision_logits_exact_baseline"]
                ),
            }
        return output

    def last_forward_audit(self) -> Dict[str, Any]:
        return dict(self._last_forward_audit)

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.tanh(self.scale_raw).abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V161_ADAPTER_SCHEMA,
            "architecture": (
                "frozen_v140_final_ground_and_geometry_score_"
                "candidatewise_zero_exact_residual_v161"
            ),
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "ranker_audit": self.ranker.audit(),
            "v140_final_ground_logits_used": True,
            "v140_geometry_score_residual_used": True,
            "v140_intermediate_context_required": False,
            "per_candidate_features_preserved": True,
            "global_scene_pool_used": False,
            "mtu3d_ground_logits_modified": True,
            "mtu3d_decision_logits_modified": False,
            "online_candidate_class_rule": (
                "official_hm3d_online_forced_frontier_through_index3_then_"
                "decision_probability_with_candidate_availability"
            ),
            "inactive_candidate_class_modified": False,
            "v140_type_logits_used_for_deployment": False,
            "candidate_score_normalization": "per_decision_valid_candidate_rms",
            "point_content_bias_free": True,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "zero_scale_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "hidden_rank": self.hidden_rank,
            "public_scale": float(torch.tanh(self.scale_raw).detach().cpu()),
            "last_forward_audit": self.last_forward_audit(),
        }


class MTU3DPTV3GroundScoreResidualV161System(
    MTU3DPTV3CandidateMemoryV32System
):
    """Apply v140 score residual directly to an authoritative MTU3D baseline."""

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
        hidden_rank: int = 16,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = V140GroundScoreResidualV161(
            ranker,
            hidden_rank=hidden_rank,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )

    @staticmethod
    def _prepare_memory(
        data_dict: Mapping[str, Any], point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        memory = _clone_tensor_container(dict(point_memory))
        if "goal_category_index" not in memory:
            if "nav3r_goal_category_index" not in data_dict:
                raise KeyError("v161 batch lacks official ObjectNav category index")
            memory["goal_category_index"] = data_dict[
                "nav3r_goal_category_index"
            ]
        memory["candidate_is_object"] = data_dict["real_obj_pad_masks"].bool()
        if "decision_index" not in memory:
            if "nav3r_decision_index" not in data_dict:
                raise KeyError("v161 batch lacks online decision index")
            memory["decision_index"] = data_dict["nav3r_decision_index"]
        return memory

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: MutableMapping[str, Any],
    ) -> Dict[str, Any]:
        baseline = self.navigation_model(
            _clone_tensor_container(dict(data_dict))
        )
        return self.point_memory_adapter(
            baseline, self._prepare_memory(data_dict, point_memory)
        )

    def forward_public_from_local_memory(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v161 gate mode: {gate_mode}")
        if baseline_output is None:
            baseline_output = self.navigation_model(
                _clone_tensor_container(dict(data_dict))
            )
        memory = self._prepare_memory(data_dict, local_memory)
        memory["gate_mode"] = gate_mode
        output = self.point_memory_adapter(baseline_output, memory)
        return self._decorate_local_output(output, memory, gate_mode=gate_mode)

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

    def public_fusion_scale(self) -> torch.Tensor:
        return self.point_memory_adapter.public_fusion_scale()


def configure_frozen_v161_training(
    system: MTU3DPTV3GroundScoreResidualV161System,
) -> Dict[str, Any]:
    """Freeze Sonata/v140/MTU3D; train only the candidate score residual."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    adapter = system.point_memory_adapter
    for module in (
        adapter.content_down,
        adapter.condition_down,
        adapter.score_up,
        adapter.gate_down,
        adapter.gate_up,
    ):
        for parameter in module.parameters():
            parameter.requires_grad = True
    adapter.scale_raw.requires_grad = True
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
        raise RuntimeError("v161 frozen backbone or v140 became trainable")
    if not trainable or not all(
        name.startswith("point_memory_adapter.") for name in trainable
    ):
        raise RuntimeError("v161 exposes unexpected trainable parameters")
    return {
        "policy": "frozen_sonata_mtu3d_v140_ground_score_residual_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": adapter.audit(),
    }
