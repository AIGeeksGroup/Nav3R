"""Fuse a causally gated v102 PTv3 hierarchy with frozen MTU3D logits.

The v102 ranker consumes every candidate-local frozen PTv3 token and predicts
both a candidate score and an object/frontier score.  V103 freezes that ranker
and the complete MTU3D model, then learns only three scalar residual gates:
object grounding, frontier grounding, and the two-way decision.  PTv3=0,
missing local evidence, and all-zero public gates are exact MTU3D baselines.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch
import torch.nn as nn

from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


V103_ADAPTER_SCHEMA = "nav3r-frozen-v102-mtu3d-hierarchical-logit-fusion/v103"


class FrozenV102HierarchicalLogitFusionV103(nn.Module):
    """Identity query hook plus bounded PTv3 ground/decision logit residuals."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3TypeRankerV66,
        *,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if layer_index != 2:
            raise ValueError("v103 is predeclared after layer 3/before layer 4")
        if not ranker_checkpoint_sha256:
            raise ValueError("v103 requires the frozen v102 checkpoint identity")
        self.ranker = ranker
        self.layer_index = int(layer_index)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()
        self.object_ground_gate_raw = nn.Parameter(torch.zeros(()))
        self.frontier_ground_gate_raw = nn.Parameter(torch.zeros(()))
        self.decision_gate_raw = nn.Parameter(torch.zeros(()))

    def train(self, mode: bool = True) -> "FrozenV102HierarchicalLogitFusionV103":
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
        # V103 is deliberately a late-logit ensemble.  The frozen MTU3D query
        # path is never perturbed, making baseline identity directly auditable.
        return query

    @staticmethod
    def _class_normalize(score: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        clean = torch.where(active, torch.nan_to_num(score), torch.zeros_like(score))
        count = active.sum(dim=-1, keepdim=True).clamp_min(1).to(score.dtype)
        centered = torch.where(
            active,
            clean - clean.sum(dim=-1, keepdim=True) / count,
            torch.zeros_like(clean),
        )
        rms = torch.sqrt(
            centered.square().sum(dim=-1, keepdim=True) / count + 1.0e-12
        )
        return torch.tanh(centered / rms)

    def residuals(
        self,
        point_memory: Mapping[str, Any],
        category_index: torch.Tensor,
        *,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> Dict[str, torch.Tensor]:
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v103 gate mode: {gate_mode}")
        memory = dict(point_memory)
        memory["candidate_is_object"] = real_object_mask.bool()
        with torch.no_grad():
            ranked = self.ranker(memory, category_index, return_attention=True)
        score = ranked["logits"].float()
        valid = memory["query_valid"].bool()
        has_points = memory["local_has_evidence"].bool()
        real = real_object_mask.bool()
        if not (score.shape == valid.shape == has_points.shape == real.shape):
            raise ValueError("v103 candidate score/mask shapes differ")
        active = valid & has_points
        object_score = self._class_normalize(score, active & real)
        frontier_score = self._class_normalize(score, active & ~real)

        type_logits = ranked["candidate_type_logits"].float()
        type_present = ranked["candidate_type_present"].bool()
        finite_type = torch.where(
            type_present, torch.nan_to_num(type_logits), torch.zeros_like(type_logits)
        )
        type_count = type_present.sum(dim=-1, keepdim=True).clamp_min(1).to(
            finite_type.dtype
        )
        type_centered = torch.where(
            type_present,
            finite_type
            - finite_type.sum(dim=-1, keepdim=True) / type_count,
            torch.zeros_like(finite_type),
        )
        bounded_type = torch.tanh(type_centered)

        if gate_mode == "raw":
            object_gate = score.new_ones(())
            frontier_gate = score.new_ones(())
            decision_gate = score.new_ones(())
        elif gate_mode == "off":
            object_gate = score.new_zeros(())
            frontier_gate = score.new_zeros(())
            decision_gate = score.new_zeros(())
        else:
            object_gate = torch.tanh(self.object_ground_gate_raw).to(score.dtype)
            frontier_gate = torch.tanh(self.frontier_ground_gate_raw).to(score.dtype)
            decision_gate = torch.tanh(self.decision_gate_raw).to(score.dtype)
        ground_gate = torch.where(real, object_gate, frontier_gate)
        ground_delta = ground_gate * (object_score + frontier_score)
        decision_delta = decision_gate * bounded_type
        return {
            "ground_delta": ground_delta,
            "decision_delta": decision_delta,
            "point_ground_score": score,
            "point_type_logits": type_logits,
            "point_type_present": type_present,
            "point_active": active,
        }

    def public_gate_by_head(self) -> Dict[str, torch.Tensor]:
        return {
            "object_ground": torch.tanh(self.object_ground_gate_raw),
            "frontier_ground": torch.tanh(self.frontier_ground_gate_raw),
            "decision": torch.tanh(self.decision_gate_raw),
        }

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.stack(
            [value.abs() for value in self.public_gate_by_head().values()]
        ).amax()

    def audit(self) -> Dict[str, Any]:
        gates = self.public_gate_by_head()
        return {
            "schema": V103_ADAPTER_SCHEMA,
            "architecture": (
                "frozen_v102_all_local_token_hierarchical_ranker_plus_three_"
                "scalar_frozen_mtu3d_logit_residuals"
            ),
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "ranker_audit": self.ranker.audit(),
            "frozen_mtu3d_query_path_modified": False,
            "trainable_heads": [
                "object_ground_scalar_gate",
                "frontier_ground_scalar_gate",
                "decision_scalar_gate",
            ],
            "candidate_local_all_ptv3_tokens_preserved_in_frozen_ranker": True,
            "ground_score_centered_within_candidate_type": True,
            "decision_score_from_ptv3_hierarchical_type_logits": True,
            "ptv3_zero_exact_frozen_mtu3d_baseline": True,
            "no_points_exact_frozen_mtu3d_baseline": True,
            "zero_gates_exact_frozen_mtu3d_baseline": True,
            "goal_coordinates_used": False,
            "public_gates": {
                name: float(value.detach().cpu()) for name, value in gates.items()
            },
        }


class MTU3DPTV3HierarchicalLogitFusionV103System(
    MTU3DPTV3CandidateMemoryV32System
):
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
        self.point_memory_adapter = FrozenV102HierarchicalLogitFusionV103(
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
            raise KeyError("v103 batch lacks official ObjectNav category index")
        residual = self.point_memory_adapter.residuals(
            point_memory,
            category_index,
            real_object_mask=data_dict["real_obj_pad_masks"],
            gate_mode=str(point_memory["gate_mode"]),
        )
        output["ground_logits"] = output["ground_logits"] + residual[
            "ground_delta"
        ].to(output["ground_logits"].dtype)
        output["og3d_logits"] = output["ground_logits"]
        output["decision_logits"] = output["decision_logits"] + residual[
            "decision_delta"
        ].to(output["decision_logits"].dtype)
        output["ptv3_hierarchical_ground_delta"] = residual["ground_delta"]
        output["ptv3_hierarchical_decision_delta"] = residual["decision_delta"]
        output["ptv3_hierarchical_point_ground_score"] = residual[
            "point_ground_score"
        ]
        output["ptv3_hierarchical_point_type_logits"] = residual[
            "point_type_logits"
        ]
        return output


def configure_frozen_v103_gate_training(
    system: MTU3DPTV3HierarchicalLogitFusionV103System,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    fusion.object_ground_gate_raw.requires_grad = True
    fusion.frontier_ground_gate_raw.requires_grad = True
    fusion.decision_gate_raw.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    expected = {
        "point_memory_adapter.object_ground_gate_raw",
        "point_memory_adapter.frontier_ground_gate_raw",
        "point_memory_adapter.decision_gate_raw",
    }
    if set(trainable) != expected:
        raise RuntimeError(f"v103 trainable boundary drifted: {trainable}")
    return {
        "policy": "frozen_sonata_mtu3d_v102_ranker_three_scalar_gates_only",
        "trainable_parameter_count": 3,
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
    }
