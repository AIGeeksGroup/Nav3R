"""Candidate-local PTv3-to-MTU3D joint-action fusion for ObjectNav v166.

The MTU3D and PTv3 backbones stay frozen.  For every MTU3D candidate, its
frozen query token attends only to that candidate's online PTv3 point tokens.
The value path is an explicit PTv3-feature x relative-geometry product, so a
PTv3-zero intervention remains an exact point-free baseline for arbitrary
trained bridge parameters.  A fold-specific v140 source supplies independent
ground and object/frontier evidence and is jointly geometry-adapted on train
scenes only.

Unlike v161, v166 can correct both within-class candidate ranking and the
object/frontier decision.  Two zero-initialized public scales and deployable
confidence gates make the untrained/public model an exact MTU3D baseline.
"""

from __future__ import annotations

import math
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


V166_ADAPTER_SCHEMA = "nav3r-candidate-local-ptv3-mtu3d-joint-action-fusion/v166"


def _masked_standardize(
    values: torch.Tensor,
    valid: torch.Tensor,
    *,
    epsilon: float = 1.0e-5,
) -> torch.Tensor:
    """Per-decision zero-centre/RMS-scale valid candidate scores."""

    if values.shape != valid.shape:
        raise ValueError("v166 score and validity tensors must have equal shapes")
    clean = torch.where(valid, torch.nan_to_num(values), torch.zeros_like(values))
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(clean.dtype)
    mean = clean.sum(dim=-1, keepdim=True) / count
    centered = torch.where(valid, clean - mean, torch.zeros_like(clean))
    # Adding epsilon before sqrt is essential for backward stability.  The
    # superficially equivalent ``sqrt(var).clamp_min(epsilon)`` has an
    # infinite derivative at var == 0; the zero gradient from clamp then
    # becomes 0 * inf == NaN.  Singleton candidate classes and equal-score
    # rows occur naturally in ObjectNav, so this must be safe by construction.
    variance = centered.square().sum(dim=-1, keepdim=True) / count
    rms = (variance + float(epsilon) ** 2).sqrt()
    return torch.where(valid, centered / rms, torch.zeros_like(centered))


def _masked_top2_margin(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    if values.shape != valid.shape:
        raise ValueError("v166 margin score and mask shapes differ")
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
        raise ValueError("v166 candidate validity/topology shapes differ")
    if decision_logits.ndim != 2 or decision_logits.shape[-1] != 2:
        raise ValueError("v166 expects two MTU3D decision logits")
    index = torch.as_tensor(
        decision_index, device=decision_logits.device, dtype=torch.long
    ).reshape(-1)
    if index.numel() == 1 and decision_logits.shape[0] != 1:
        index = index.expand(decision_logits.shape[0])
    if index.shape[0] != decision_logits.shape[0]:
        raise ValueError("v166 decision index batch shape drifted")
    object_count = (valid & is_object).sum(dim=-1)
    frontier_count = (valid & ~is_object).sum(dim=-1)
    if bool(((object_count + frontier_count) == 0).any()):
        raise ValueError("v166 online candidate class is empty")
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
        raise RuntimeError("v166 deployed MTU3D candidate mask is empty")
    return active, choose_object.long()


class V140MTU3DJointActionFusionV166(nn.Module):
    """Fuse MTU3D candidate queries with local PTv3 geometry and v140 scores."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3GeometricShellRankerV140,
        *,
        query_dim: int = 768,
        hidden_rank: int = 64,
        geometry_rank: int = 8,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if ranker.audit().get("schema") != V140_AUDIT_SCHEMA:
            raise ValueError("v166 requires an audited v140 ranker")
        if min(query_dim, hidden_rank, geometry_rank) < 1:
            raise ValueError("v166 query/hidden/geometry ranks must be positive")
        if not ranker_checkpoint_sha256:
            raise ValueError("v166 requires the frozen v140 checkpoint identity")
        self.ranker = ranker
        self.query_dim = int(query_dim)
        self.hidden_rank = int(hidden_rank)
        self.geometry_rank = int(geometry_rank)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        self.query_norm = nn.LayerNorm(self.query_dim, elementwise_affine=False)
        self.point_norm = nn.LayerNorm(
            int(self.ranker.point_feature_dim), elementwise_affine=False
        )
        self.semantic_norm = nn.LayerNorm(
            int(self.ranker.semantic_feature_dim), elementwise_affine=False
        )
        basis_dim = int(self.ranker.geometry_basis_dim)
        self.query_down = nn.Linear(self.query_dim, self.hidden_rank, bias=False)
        self.point_key = nn.Linear(
            int(self.ranker.point_feature_dim), self.hidden_rank, bias=False
        )
        self.semantic_key = nn.Linear(
            int(self.ranker.semantic_feature_dim), self.hidden_rank, bias=False
        )
        self.geometry_key = nn.Linear(basis_dim, self.hidden_rank, bias=False)
        self.geometry_point_down = nn.Linear(
            int(self.ranker.point_feature_dim), self.geometry_rank, bias=False
        )
        self.geometry_value_up = nn.Linear(
            self.geometry_rank * basis_dim, self.hidden_rank, bias=False
        )
        self.candidate_content_down = nn.Linear(
            2 * self.hidden_rank + 2, self.hidden_rank, bias=False
        )
        self.candidate_score_up = nn.Linear(self.hidden_rank, 1, bias=False)
        self.candidate_gate_down = nn.Linear(6, self.hidden_rank, bias=False)
        self.candidate_gate_up = nn.Linear(self.hidden_rank, 1, bias=False)
        self.type_content_down = nn.Linear(2, self.hidden_rank, bias=False)
        self.type_score_up = nn.Linear(self.hidden_rank, 1, bias=False)
        self.type_gate_down = nn.Linear(4, self.hidden_rank, bias=False)
        self.type_gate_up = nn.Linear(self.hidden_rank, 1, bias=False)
        nn.init.normal_(self.candidate_score_up.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.type_score_up.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.candidate_gate_up.weight)
        nn.init.zeros_(self.type_gate_up.weight)
        self.candidate_scale_raw = nn.Parameter(torch.zeros(()))
        self.type_scale_raw = nn.Parameter(torch.zeros(()))
        # Deployment-only conservative multipliers are intentionally not
        # tensors/buffers: they never enter a checkpoint or training state.
        # Defaults exactly reproduce every existing v166 artifact.
        self.deployment_candidate_scale_multiplier = 1.0
        self.deployment_type_scale_multiplier = 1.0
        self._last_forward_audit: Dict[str, Any] = {}

    def configure_deployment_multipliers(
        self, *, candidate: float = 1.0, candidate_type: float = 1.0
    ) -> None:
        candidate = float(candidate)
        candidate_type = float(candidate_type)
        if not (0.0 <= candidate <= 1.0 and 0.0 <= candidate_type <= 1.0):
            raise ValueError("v166 deployment multipliers must be in [0, 1]")
        self.deployment_candidate_scale_multiplier = candidate
        self.deployment_type_scale_multiplier = candidate_type

    def train(self, mode: bool = True) -> "V140MTU3DJointActionFusionV166":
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
                raise ValueError("v166 local confidence shape drifted")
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

    @staticmethod
    def _aggregate_type_max(
        values: torch.Tensor,
        candidate_type: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        aggregated = []
        present_values = []
        for type_index in range(2):
            mask = valid & (candidate_type == type_index)
            present = mask.any(dim=-1)
            value = values.masked_fill(~mask, -torch.inf).amax(dim=-1)
            aggregated.append(torch.where(present, value, torch.zeros_like(value)))
            present_values.append(present)
        return torch.stack(aggregated, dim=-1), torch.stack(present_values, dim=-1)

    def _query_point_context(
        self,
        query_features: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.nan_to_num(point_memory["local_backbone_features"])
        semantics = torch.nan_to_num(point_memory["local_semantic_features"])
        semantic_valid = point_memory["local_semantic_mask"].bool()
        if query_features.shape[:2] != features.shape[:2]:
            raise ValueError("v166 MTU3D query and PTv3 candidates do not align")
        if query_features.shape[-1] != self.query_dim:
            raise ValueError("v166 MTU3D query feature dimension drifted")
        dtype = self.query_down.weight.dtype
        basis, _, token_valid = self.ranker._geometry_basis(
            point_memory, dtype=dtype
        )
        clean_features = self.point_norm(features.to(dtype))
        clean_semantics = self.semantic_norm(semantics.to(dtype))
        clean_semantics = clean_semantics * semantic_valid.unsqueeze(-1).to(dtype)
        query = self.query_down(self.query_norm(query_features.detach().to(dtype)))
        key = (
            self.point_key(clean_features)
            + self.semantic_key(clean_semantics)
            + self.geometry_key(basis)
        )
        point_factor = self.geometry_point_down(clean_features)
        value = self.geometry_value_up(
            (point_factor.unsqueeze(-1) * basis.unsqueeze(-2)).flatten(-2)
        )
        attention_logits = (
            query.unsqueeze(-2) * key
        ).sum(dim=-1) / math.sqrt(self.hidden_rank)
        attention_logits = attention_logits.masked_fill(~token_valid, -torch.inf)
        present = token_valid.any(dim=-1)
        attention = torch.softmax(attention_logits, dim=-1)
        attention = torch.where(
            present.unsqueeze(-1), attention, torch.zeros_like(attention)
        )
        context = (attention.unsqueeze(-1) * value).sum(dim=-2)
        active = point_memory["query_valid"].bool() & present
        context = context * active.unsqueeze(-1).to(dtype)
        return context, active

    def forward(
        self,
        baseline_output: Mapping[str, Any],
        point_memory: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if (
            "ground_logits" not in baseline_output
            or "decision_logits" not in baseline_output
            or "mtu3d_query_features" not in baseline_output
        ):
            raise KeyError("v166 baseline lacks MTU3D ground/decision logits")
        if "goal_category_index" not in point_memory:
            raise KeyError("v166 point memory lacks official goal category index")
        if "candidate_is_object" not in point_memory:
            raise KeyError("v166 point memory lacks candidate topology")
        if "decision_index" not in point_memory:
            raise KeyError("v166 point memory lacks online decision index")
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v166 gate mode: {gate_mode}")
        ranked = self.ranker(
            point_memory,
            point_memory["goal_category_index"],
            return_attention=True,
        )
        valid = point_memory["query_valid"].bool()
        baseline_logits = baseline_output["ground_logits"]
        if baseline_logits.shape != valid.shape:
            raise ValueError("v166 baseline candidates do not match point memory")
        source_logits = ranked["logits"].to(baseline_logits.dtype)
        geometry_logits = ranked["geometry_score_residual"].to(
            baseline_logits.dtype
        )
        if source_logits.shape != valid.shape or geometry_logits.shape != valid.shape:
            raise ValueError("v166 v140 final score shapes drifted")

        context, context_active = self._query_point_context(
            baseline_output["mtu3d_query_features"], point_memory
        )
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
        baseline_decision_logits = baseline_output["decision_logits"]
        decision_margin = torch.tanh(
            _masked_top2_margin(
                baseline_decision_logits, decision_valid
            )
        ).expand_as(baseline_logits)
        source_margin = torch.tanh(
            _masked_top2_margin(source_logits, valid)
        ).expand_as(baseline_logits)
        query_hidden = self.query_down(
            self.query_norm(
                baseline_output["mtu3d_query_features"].detach().to(
                    self.query_down.weight.dtype
                )
            )
        )
        interaction = query_hidden * context
        context_strength = torch.tanh(
            context.float().norm(dim=-1) / math.sqrt(self.hidden_rank)
        ).to(baseline_logits.dtype)
        content = torch.cat(
            (
                context,
                interaction,
                source_z.unsqueeze(-1).to(context.dtype),
                geometry_z.unsqueeze(-1).to(context.dtype),
            ),
            dim=-1,
        )
        condition = torch.stack(
            (
                baseline_z,
                quality,
                baseline_margin,
                decision_margin,
                source_margin,
                context_strength,
            ),
            dim=-1,
        )
        dtype = self.candidate_content_down.weight.dtype
        candidate_score = torch.tanh(
            self.candidate_score_up(
                F.gelu(self.candidate_content_down(content.to(dtype)))
            ).squeeze(-1)
        )
        candidate_gate = torch.sigmoid(
            self.candidate_gate_up(
                F.gelu(self.candidate_gate_down(condition.to(dtype)))
            ).squeeze(-1)
        )
        candidate_residual = (
            candidate_score
            * candidate_gate
            * quality.to(dtype)
            * context_active.to(dtype)
            * valid.to(dtype)
        )

        candidate_type = point_memory["candidate_is_object"].long()
        context_candidate_score = (
            interaction * context
        ).sum(dim=-1) / math.sqrt(self.hidden_rank)
        context_type, type_present = self._aggregate_type_max(
            context_candidate_score, candidate_type, valid & context_active
        )
        source_type = torch.nan_to_num(
            ranked["candidate_type_logits"].to(dtype),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        source_type_present = ranked["candidate_type_present"].bool()
        type_present = type_present & source_type_present
        source_type_z = _masked_standardize(source_type, type_present)
        context_type_z = _masked_standardize(context_type, type_present)
        type_content = torch.stack((source_type_z, context_type_z), dim=-1)
        type_score = torch.tanh(
            self.type_score_up(
                F.gelu(self.type_content_down(type_content.to(dtype)))
            ).squeeze(-1)
        )
        type_quality, _ = self._aggregate_type_max(
            quality.to(dtype), candidate_type, valid & context_active
        )
        type_margin = torch.tanh(
            _masked_top2_margin(source_type, source_type_present)
        ).expand_as(source_type)
        decision_margin_type = decision_margin[:, :1].expand_as(source_type)
        context_type_strength = torch.tanh(context_type.abs())
        type_condition = torch.stack(
            (type_quality, type_margin, decision_margin_type, context_type_strength),
            dim=-1,
        )
        type_gate = torch.sigmoid(
            self.type_gate_up(
                F.gelu(self.type_gate_down(type_condition.to(dtype)))
            ).squeeze(-1)
        )
        type_residual = type_score * type_gate * type_quality * type_present.to(dtype)
        type_count = type_present.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype)
        type_center = (
            type_residual * type_present.to(dtype)
        ).sum(dim=-1, keepdim=True) / type_count
        type_residual = (type_residual - type_center) * type_present.to(dtype)
        decision_index = torch.as_tensor(
            point_memory["decision_index"], device=type_residual.device
        ).reshape(-1)
        decision_enabled = (decision_index > 3).to(dtype).unsqueeze(-1)
        type_residual = type_residual * decision_enabled

        public_candidate_scale = torch.tanh(self.candidate_scale_raw).to(dtype) * float(
            self.deployment_candidate_scale_multiplier
        )
        public_type_scale = torch.tanh(self.type_scale_raw).to(dtype) * float(
            self.deployment_type_scale_multiplier
        )
        if gate_mode == "raw":
            candidate_scale = candidate_residual.new_ones(())
            type_scale = type_residual.new_ones(())
        elif gate_mode == "off":
            candidate_scale = candidate_residual.new_zeros(())
            type_scale = type_residual.new_zeros(())
        else:
            candidate_scale = public_candidate_scale
            type_scale = public_type_scale
        candidate_delta = candidate_scale * candidate_residual
        decision_delta = type_scale * type_residual

        output = dict(baseline_output)
        fused_ground = baseline_logits + candidate_delta.to(baseline_logits.dtype)
        fused_decision = baseline_decision_logits + decision_delta.to(
            baseline_decision_logits.dtype
        )
        output["ground_logits"] = fused_ground
        output["og3d_logits"] = fused_ground
        output["decision_logits"] = fused_decision
        active_class, online_decision_prediction = online_mtu3d_candidate_class_mask(
            fused_decision,
            point_memory["candidate_is_object"],
            valid,
            point_memory["decision_index"],
        )
        output["v166_source_ground_logits"] = source_logits
        output["v166_geometry_score_residual"] = geometry_logits
        output["v166_source_type_logits"] = source_type
        output["v166_candidate_cross_context"] = context
        output["v166_candidate_residual"] = candidate_residual
        output["v166_type_residual"] = type_residual
        output["v166_candidate_gate"] = candidate_gate
        output["v166_type_gate"] = type_gate
        output["v166_online_candidate_class_mask"] = active_class
        output["v166_online_decision_prediction"] = online_decision_prediction
        output["v166_decision_logits_exact_baseline"] = torch.equal(
            output["decision_logits"], baseline_output["decision_logits"]
        )
        with torch.no_grad():
            ground_absolute = candidate_delta.detach().abs()
            decision_absolute = decision_delta.detach().abs()
            self._last_forward_audit = {
                "gate_mode": gate_mode,
                "public_candidate_scale": float(
                    public_candidate_scale.detach().cpu()
                ),
                "public_type_scale": float(
                    public_type_scale.detach().cpu()
                ),
                "checkpoint_candidate_scale": float(
                    torch.tanh(self.candidate_scale_raw).detach().cpu()
                ),
                "checkpoint_type_scale": float(
                    torch.tanh(self.type_scale_raw).detach().cpu()
                ),
                "deployment_candidate_scale_multiplier": float(
                    self.deployment_candidate_scale_multiplier
                ),
                "deployment_type_scale_multiplier": float(
                    self.deployment_type_scale_multiplier
                ),
                "valid_candidate_count": int(valid.sum().detach().cpu()),
                "active_online_candidate_count": int(
                    active_class.sum().detach().cpu()
                ),
                "online_decision_prediction": int(
                    online_decision_prediction.reshape(-1)[0].detach().cpu()
                ),
                "cross_attention_active_candidate_count": int(
                    context_active.sum().detach().cpu()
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
                "type_gate_mean": float(
                    type_gate[type_present].detach().float().mean().cpu()
                ) if bool(type_present.any()) else 0.0,
                "ground_delta_max_abs": float(ground_absolute.max().cpu()),
                "ground_delta_nonzero_fraction": float(
                    (ground_absolute[valid] > 0).float().mean().cpu()
                ),
                "decision_delta_max_abs": float(decision_absolute.max().cpu()),
                "decision_delta_nonzero_fraction": float(
                    (decision_absolute > 0).float().mean().cpu()
                ),
                "decision_logits_exact_baseline": bool(
                    output["v166_decision_logits_exact_baseline"]
                ),
            }
        return output

    def last_forward_audit(self) -> Dict[str, Any]:
        return dict(self._last_forward_audit)

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.maximum(
            torch.tanh(self.candidate_scale_raw).abs()
            * float(self.deployment_candidate_scale_multiplier),
            torch.tanh(self.type_scale_raw).abs()
            * float(self.deployment_type_scale_multiplier),
        )

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V166_ADAPTER_SCHEMA,
            "architecture": (
                "mtu3d_candidate_query_to_local_ptv3_feature_x_geometry_"
                "cross_attention_plus_v140_ground_and_type_joint_residual_v166"
            ),
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_geometry_subset_jointly_trainable": True,
            "ranker_audit": self.ranker.audit(),
            "v140_final_ground_logits_used": True,
            "v140_geometry_score_residual_used": True,
            "v140_type_logits_used_for_deployment": True,
            "mtu3d_candidate_query_features_used": True,
            "candidate_local_ptv3_tokens_cross_attended": True,
            "ptv3_feature_x_relative_geometry_value_path": True,
            "per_candidate_features_preserved": True,
            "global_scene_pool_used": False,
            "mtu3d_ground_logits_modified": True,
            "mtu3d_decision_logits_modified_after_forced_scan": True,
            "online_candidate_class_rule": (
                "official_hm3d_online_forced_frontier_through_index3_then_"
                "decision_probability_with_candidate_availability"
            ),
            "candidate_score_normalization": "per_decision_valid_candidate_rms",
            "point_content_bias_free": True,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "zero_scale_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "query_dim": self.query_dim,
            "hidden_rank": self.hidden_rank,
            "geometry_rank": self.geometry_rank,
            "public_candidate_scale": float(
                torch.tanh(self.candidate_scale_raw).detach().cpu()
            ) * float(self.deployment_candidate_scale_multiplier),
            "public_type_scale": float(
                torch.tanh(self.type_scale_raw).detach().cpu()
            ) * float(self.deployment_type_scale_multiplier),
            "checkpoint_candidate_scale": float(
                torch.tanh(self.candidate_scale_raw).detach().cpu()
            ),
            "checkpoint_type_scale": float(
                torch.tanh(self.type_scale_raw).detach().cpu()
            ),
            "deployment_candidate_scale_multiplier": float(
                self.deployment_candidate_scale_multiplier
            ),
            "deployment_type_scale_multiplier": float(
                self.deployment_type_scale_multiplier
            ),
            "last_forward_audit": self.last_forward_audit(),
        }


class MTU3DPTV3JointActionFusionV166System(
    MTU3DPTV3CandidateMemoryV32System
):
    """Apply candidate-local point evidence to MTU3D joint-action scores."""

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
        self.point_memory_adapter = V140MTU3DJointActionFusionV166(
            ranker,
            query_dim=int(source_attention.embed_dim),
            hidden_rank=hidden_rank,
            geometry_rank=geometry_rank,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )

    @staticmethod
    def _prepare_memory(
        data_dict: Mapping[str, Any], point_memory: Mapping[str, Any]
    ) -> Dict[str, Any]:
        memory = _clone_tensor_container(dict(point_memory))
        if "goal_category_index" not in memory:
            if "nav3r_goal_category_index" not in data_dict:
                raise KeyError("v166 batch lacks official ObjectNav category index")
            memory["goal_category_index"] = data_dict[
                "nav3r_goal_category_index"
            ]
        memory["candidate_is_object"] = data_dict["real_obj_pad_masks"].bool()
        if "decision_index" not in memory:
            if "nav3r_decision_index" not in data_dict:
                raise KeyError("v166 batch lacks online decision index")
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
            raise ValueError(f"unknown v166 gate mode: {gate_mode}")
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


def configure_frozen_v166_training(
    system: MTU3DPTV3JointActionFusionV166System,
) -> Dict[str, Any]:
    """Freeze Sonata/MTU3D; train the point bridge and v140 geometry subset."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    adapter = system.point_memory_adapter
    for module in (
        adapter.query_down,
        adapter.point_key,
        adapter.semantic_key,
        adapter.geometry_key,
        adapter.geometry_point_down,
        adapter.geometry_value_up,
        adapter.candidate_content_down,
        adapter.candidate_score_up,
        adapter.candidate_gate_down,
        adapter.candidate_gate_up,
        adapter.type_content_down,
        adapter.type_score_up,
        adapter.type_gate_down,
        adapter.type_gate_up,
        adapter.ranker.geometry_point_down,
        adapter.ranker.geometry_outer_out,
        adapter.ranker.geometry_key,
        adapter.ranker.geometry_shell_mix,
        adapter.ranker.goal_shell_weight,
        adapter.ranker.type_context_score,
    ):
        for parameter in module.parameters():
            parameter.requires_grad = True
    for parameter in (
        adapter.candidate_scale_raw,
        adapter.type_scale_raw,
        adapter.ranker.geometry_attention_temperature_raw,
        adapter.ranker.geometry_score_scale_raw,
        adapter.ranker.goal_type_scale_raw,
        adapter.ranker.type_residual_scale_raw,
    ):
        parameter.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters()
        if parameter.requires_grad
    ]
    if any(
        name.startswith("navigation_model.")
        or name.startswith("point_encoder.")
        for name in trainable
    ):
        raise RuntimeError("v166 frozen MTU3D or PTv3 backbone became trainable")
    if not trainable or not all(
        name.startswith("point_memory_adapter.") for name in trainable
    ):
        raise RuntimeError("v166 exposes unexpected trainable parameters")
    return {
        "policy": (
            "frozen_sonata_mtu3d_with_candidate_local_cross_attention_"
            "and_train_only_v140_geometry_subset"
        ),
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": adapter.audit(),
    }
