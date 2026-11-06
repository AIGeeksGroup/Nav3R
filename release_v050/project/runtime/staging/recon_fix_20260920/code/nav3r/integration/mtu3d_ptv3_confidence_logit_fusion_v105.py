"""State-adaptive late fusion of frozen PTv3 evidence and frozen MTU3D.

V103 used one global scalar for each of object grounding, frontier grounding,
and object/frontier decision.  V105 keeps both backbones and the point ranker
frozen, but conditions each residual scale on four label-free state features:
point margin, MTU3D margin, top-1 agreement, and local point coverage.  A
zero point score still produces an exact MTU3D baseline for every parameter
value.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn

from .mtu3d_ptv3_candidate_memory_v32 import MTU3DPTV3CandidateMemoryV32System
from .mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


V105_ADAPTER_SCHEMA = "nav3r-frozen-v102-mtu3d-confidence-logit-fusion/v105"
V105_EMBEDDED_RANKER_SCHEMA = "nav3r-v105-embedded-frozen-v102-ranker/v1"


def embed_frozen_v102_ranker(
    ranker: CandidateLocalPTV3TypeRankerV66,
    *,
    ranker_variant: str,
    source_checkpoint_sha256: str,
) -> Dict[str, Any]:
    """Package the exact frozen hierarchical ranker used by a v105 gate."""

    supported = {
        "v66_type_hierarchical",
        "v104_goal_type_hierarchical",
        "v106_dual_type_hierarchical",
        "v107_max_type_hierarchical",
    }
    if ranker_variant not in supported:
        raise ValueError(f"unsupported v105 ranker variant: {ranker_variant}")
    if not source_checkpoint_sha256:
        raise ValueError("v105 embedded ranker needs its source checkpoint hash")
    state = {
        name: value.detach().cpu().clone()
        for name, value in ranker.state_dict().items()
    }
    return {
        "schema": V105_EMBEDDED_RANKER_SCHEMA,
        "ranker_variant": str(ranker_variant),
        "source_checkpoint_sha256": str(source_checkpoint_sha256),
        "state_dict_sha256": tensor_state_sha256(state),
        "state_dict": state,
        "categories": list(ranker.categories),
        "point_feature_dim": int(ranker.point_feature_dim),
        "semantic_feature_dim": int(ranker.semantic_feature_dim),
        "rank": int(ranker.rank),
        "heads": int(ranker.num_heads),
        "model_audit": ranker.audit(),
    }


def load_embedded_frozen_v102_ranker(
    payload: Mapping[str, Any],
) -> CandidateLocalPTV3TypeRankerV66:
    """Restore a v105 ranker while checking tensors and architecture identity."""

    if payload.get("schema") != V105_EMBEDDED_RANKER_SCHEMA:
        raise ValueError("v105 embedded frozen ranker schema mismatch")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("v105 embedded frozen ranker has no state")
    if tensor_state_sha256(state) != payload.get("state_dict_sha256"):
        raise ValueError("v105 embedded frozen ranker tensor hash mismatch")
    if not str(payload.get("source_checkpoint_sha256", "")):
        raise ValueError("v105 embedded frozen ranker lacks source identity")
    from .ptv3_candidate_dual_type_ranker_v106 import (
        CandidateLocalPTV3DualTypeRankerV106,
    )
    from .ptv3_candidate_goal_type_ranker_v104 import (
        CandidateLocalPTV3GoalTypeRankerV104,
    )
    from .ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )

    ranker_class = {
        "v66_type_hierarchical": CandidateLocalPTV3TypeRankerV66,
        "v104_goal_type_hierarchical": CandidateLocalPTV3GoalTypeRankerV104,
        "v106_dual_type_hierarchical": CandidateLocalPTV3DualTypeRankerV106,
        "v107_max_type_hierarchical": CandidateLocalPTV3MaxTypeRankerV107,
    }.get(str(payload.get("ranker_variant")))
    if ranker_class is None:
        raise ValueError("v105 embedded frozen ranker variant is unsupported")
    ranker = ranker_class(
        categories=[str(value) for value in payload["categories"]],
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
        raise ValueError("v105 embedded frozen ranker architecture audit drift")
    return ranker


class _ConfidenceHead(nn.Module):
    """Six-parameter bounded state gate with an identity initialization."""

    def __init__(self) -> None:
        super().__init__()
        self.scale_raw = nn.Parameter(torch.zeros(()))
        self.feature_weight = nn.Parameter(torch.zeros(4))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        reliability = torch.sigmoid(
            (features * self.feature_weight.to(features.dtype)).sum(dim=-1)
            + self.bias.to(features.dtype)
        )
        return torch.tanh(self.scale_raw).to(features.dtype) * reliability


class FrozenV102ConfidenceLogitFusionV105(nn.Module):
    """Frozen ranker plus three small state-adaptive residual gates."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3TypeRankerV66,
        *,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if layer_index != 2:
            raise ValueError("v105 is predeclared after layer 3/before layer 4")
        if not ranker_checkpoint_sha256:
            raise ValueError("v105 requires the frozen v102 checkpoint identity")
        self.ranker = ranker
        self.layer_index = int(layer_index)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()
        self.object_ground_gate = _ConfidenceHead()
        self.frontier_ground_gate = _ConfidenceHead()
        self.decision_gate = _ConfidenceHead()

    def train(self, mode: bool = True) -> "FrozenV102ConfidenceLogitFusionV105":
        super().train(mode)
        self.ranker.eval()
        return self

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        del point_memory
        if int(layer_index) != self.layer_index:
            return query
        return query

    @staticmethod
    def _normalize(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask, torch.nan_to_num(score), torch.zeros_like(score))
        count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(score.dtype)
        centered = torch.where(
            mask,
            clean - clean.sum(dim=-1, keepdim=True) / count,
            torch.zeros_like(clean),
        )
        rms = torch.sqrt(
            centered.square().sum(dim=-1, keepdim=True) / count + 1.0e-12
        )
        return torch.tanh(centered / rms)

    @staticmethod
    def _features(
        point_score: torch.Tensor,
        baseline_score: torch.Tensor,
        valid: torch.Tensor,
        evidence: torch.Tensor,
    ) -> torch.Tensor:
        """Return bounded margin/agreement/coverage features for one head."""

        point = FrozenV102ConfidenceLogitFusionV105._normalize(
            point_score, valid & evidence
        )
        baseline = FrozenV102ConfidenceLogitFusionV105._normalize(
            baseline_score, valid
        )
        point_masked = point.masked_fill(~(valid & evidence), float("-inf"))
        baseline_masked = baseline.masked_fill(~valid, float("-inf"))
        point_top = point_masked.topk(k=min(2, point.shape[-1]), dim=-1).values
        baseline_top = baseline_masked.topk(
            k=min(2, baseline.shape[-1]), dim=-1
        ).values

        def margin(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            present = mask.sum(dim=-1)
            if values.shape[-1] == 1:
                result = torch.zeros_like(values[:, 0])
            else:
                result = values[:, 0] - values[:, 1]
            return torch.where(
                present >= 2,
                torch.nan_to_num(result).tanh(),
                torch.zeros_like(result),
            )

        point_argmax = point_masked.argmax(dim=-1)
        baseline_argmax = baseline_masked.argmax(dim=-1)
        both_present = (valid & evidence).any(dim=-1) & valid.any(dim=-1)
        agreement = (point_argmax == baseline_argmax).to(point.dtype) * both_present.to(
            point.dtype
        )
        coverage = (valid & evidence).sum(dim=-1).to(point.dtype) / valid.sum(
            dim=-1
        ).clamp_min(1).to(point.dtype)
        return torch.stack(
            [
                margin(point_top, valid & evidence),
                margin(baseline_top, valid),
                agreement,
                coverage,
            ],
            dim=-1,
        )

    def residuals(
        self,
        point_memory: Mapping[str, Any],
        category_index: torch.Tensor,
        *,
        real_object_mask: torch.Tensor,
        baseline_ground_logits: torch.Tensor,
        baseline_decision_logits: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v105 gate mode: {gate_mode}")
        memory = dict(point_memory)
        memory["candidate_is_object"] = real_object_mask.bool()
        with torch.no_grad():
            ranked = self.ranker(memory, category_index, return_attention=True)
        score = ranked["logits"].float()
        baseline_ground = baseline_ground_logits.float()
        baseline_decision = baseline_decision_logits.float()
        valid = memory["query_valid"].bool()
        evidence = memory["local_has_evidence"].bool()
        real = real_object_mask.bool()
        if not (
            score.shape
            == baseline_ground.shape
            == valid.shape
            == evidence.shape
            == real.shape
        ):
            raise ValueError("v105 ground score/mask shapes differ")
        active = valid & evidence
        object_mask = valid & real
        frontier_mask = valid & ~real
        object_active = active & real
        frontier_active = active & ~real
        object_score = self._normalize(score, object_active)
        frontier_score = self._normalize(score, frontier_active)
        object_features = self._features(
            score, baseline_ground, object_mask, object_active
        )
        frontier_features = self._features(
            score, baseline_ground, frontier_mask, frontier_active
        )

        type_logits = ranked["candidate_type_logits"].float()
        type_present = ranked["candidate_type_present"].bool()
        finite_type = torch.where(
            type_present, torch.nan_to_num(type_logits), torch.zeros_like(type_logits)
        )
        bounded_type = self._normalize(finite_type, type_present)
        type_evidence = torch.stack(
            ((active & ~real).any(dim=-1), (active & real).any(dim=-1)),
            dim=-1,
        ) & type_present
        decision_features = self._features(
            finite_type,
            baseline_decision,
            type_present,
            type_evidence,
        )
        if gate_mode == "raw":
            object_gate = score.new_ones(score.shape[0])
            frontier_gate = score.new_ones(score.shape[0])
            decision_gate = score.new_ones(score.shape[0])
        elif gate_mode == "off":
            object_gate = score.new_zeros(score.shape[0])
            frontier_gate = score.new_zeros(score.shape[0])
            decision_gate = score.new_zeros(score.shape[0])
        else:
            object_gate = self.object_ground_gate(object_features)
            frontier_gate = self.frontier_ground_gate(frontier_features)
            decision_gate = self.decision_gate(decision_features)
        ground_gate = torch.where(
            real, object_gate[:, None], frontier_gate[:, None]
        )
        ground_delta = ground_gate * (object_score + frontier_score)
        decision_delta = decision_gate[:, None] * bounded_type
        return {
            "ground_delta": ground_delta,
            "decision_delta": decision_delta,
            "point_ground_score": score,
            "point_type_logits": type_logits,
            "point_type_present": type_present,
            "point_active": active,
            "object_gate": object_gate,
            "frontier_gate": frontier_gate,
            "decision_gate": decision_gate,
            "object_features": object_features,
            "frontier_features": frontier_features,
            "decision_features": decision_features,
        }

    def public_parameters(self) -> Dict[str, Any]:
        return {
            name: {
                "scale": head.scale_raw.tanh(),
                "feature_weight": head.feature_weight,
                "bias": head.bias,
            }
            for name, head in (
                ("object_ground", self.object_ground_gate),
                ("frontier_ground", self.frontier_ground_gate),
                ("decision", self.decision_gate),
            )
        }

    def public_fusion_scale(self) -> torch.Tensor:
        """Return a legacy scalar summary without changing fusion predictions.

        The navigation runtime records one scalar ``ptv3_fusion_scale`` in its
        per-decision metadata.  V105 introduced separate state-adaptive heads,
        so the faithful scalar summary is the largest absolute public scale
        across those heads.  Calling ``public_parameters`` here deliberately
        preserves subclass calibration (for example, V108's expanded range).
        """
        return torch.stack(
            [
                value["scale"].abs()
                for value in self.public_parameters().values()
            ]
        ).amax()

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V105_ADAPTER_SCHEMA,
            "architecture": "frozen_ranker_and_mtu3d_state_adaptive_confidence_logit_residual",
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "ranker_audit": self.ranker.audit(),
            "frozen_mtu3d_query_path_modified": False,
            "gate_features": [
                "point_top2_margin",
                "frozen_mtu3d_top2_margin",
                "point_mtu3d_top1_agreement",
                "local_point_evidence_fraction",
            ],
            "trainable_parameter_count": sum(
                parameter.numel()
                for name, parameter in self.named_parameters()
                if not name.startswith("ranker.")
            ),
            "ptv3_zero_exact_frozen_mtu3d_baseline": True,
            "goal_coordinates_used": False,
        }


class MTU3DPTV3ConfidenceLogitFusionV105System(MTU3DPTV3CandidateMemoryV32System):
    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        ranker: CandidateLocalPTV3TypeRankerV66,
        ranker_checkpoint_sha256: str,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    ) -> None:
        super().__init__(
            point_encoder,
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shells=shells,
        )
        self.point_memory_adapter = FrozenV102ConfidenceLogitFusionV105(
            ranker,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        output = super()._navigation_forward(data_dict, point_memory)
        category_index = data_dict.get("nav3r_goal_category_index")
        if category_index is None:
            raise KeyError("v105 batch lacks official ObjectNav category index")
        residual = self.point_memory_adapter.residuals(
            point_memory,
            category_index,
            real_object_mask=data_dict["real_obj_pad_masks"],
            baseline_ground_logits=output["ground_logits"],
            baseline_decision_logits=output["decision_logits"],
            gate_mode=str(point_memory["gate_mode"]),
        )
        output["ground_logits"] = output["ground_logits"] + residual[
            "ground_delta"
        ].to(output["ground_logits"].dtype)
        output["og3d_logits"] = output["ground_logits"]
        output["decision_logits"] = output["decision_logits"] + residual[
            "decision_delta"
        ].to(output["decision_logits"].dtype)
        output["ptv3_confidence_ground_delta"] = residual["ground_delta"]
        output["ptv3_confidence_decision_delta"] = residual["decision_delta"]
        return output


def configure_frozen_v105_training(
    system: MTU3DPTV3ConfidenceLogitFusionV105System,
    *,
    ground_only: bool = False,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for name, parameter in fusion.named_parameters():
        parameter.requires_grad = not name.startswith("ranker.") and not (
            ground_only and name.startswith("decision_gate.")
        )
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    expected_count = 12 if ground_only else 18
    observed_count = sum(
        parameter.numel() for parameter in system.parameters() if parameter.requires_grad
    )
    if observed_count != expected_count:
        raise RuntimeError(f"v105 trainable boundary drifted: {observed_count}")
    return {
        "policy": (
            "frozen_sonata_mtu3d_v102_ranker_confidence_ground_gates_only"
            if ground_only
            else "frozen_sonata_mtu3d_v102_ranker_confidence_gates_only"
        ),
        "ground_only": bool(ground_only),
        "trainable_parameter_count": observed_count,
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
    }
