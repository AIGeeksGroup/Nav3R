"""Direct class-centered grounding residual from v77 candidate PTv3 evidence.

V99 retains v77's goal/candidate-conditioned local PTv3 attention as the
evidence scorer, but keeps the frozen layer-4 query path unchanged.  A bounded
score, centered and normalized independently within object/frontier candidate
classes, is added directly to the frozen MTU3D grounding logits through two
zero-initialized gates.  Frozen decision logits are never modified.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DCandidateLocalPointMemoryV77,
    MTU3DPTV3CandidateMemoryV77System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V99_ADAPTER_SCHEMA = (
    "nav3r-mtu3d-ptv3-class-centered-direct-ground-residual-adapter/v99"
)


class MTU3DCandidateLocalPointMemoryV99(MTU3DCandidateLocalPointMemoryV77):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The internal v77 residual is deliberately disabled in v99.  Its
        # attention and point auxiliary remain the deployed evidence scorer.
        del self.fusion._parameters["gate_raw"]
        self.object_logit_gate_raw = torch.nn.Parameter(torch.zeros(()))
        self.frontier_logit_gate_raw = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def _class_normalize(
        score: torch.Tensor, active: torch.Tensor
    ) -> torch.Tensor:
        clean = torch.where(active, torch.nan_to_num(score), torch.zeros_like(score))
        count = active.sum(dim=-1, keepdim=True).clamp_min(1).to(score.dtype)
        center = clean.sum(dim=-1, keepdim=True) / count
        centered = torch.where(active, clean - center, torch.zeros_like(clean))
        # Put epsilon *inside* sqrt.  ``sqrt(0).clamp_min(eps)`` has a finite
        # forward value but its backward path can still form 0 * inf.  A
        # singleton object/frontier class therefore poisoned every scorer
        # parameter after one optimizer step in the real 130+1 candidate
        # batch.  The inside-sqrt epsilon makes both passes finite.
        rms = torch.sqrt(
            centered.square().sum(dim=-1, keepdim=True) / count + 1.0e-12
        )
        return torch.tanh(centered / rms)

    def direct_ground_delta(
        self,
        score: torch.Tensor,
        *,
        query_valid: torch.Tensor,
        local_has_evidence: torch.Tensor,
        real_object_mask: torch.Tensor,
        gate_mode: str,
    ) -> torch.Tensor:
        if gate_mode not in {"raw", "public", "off"}:
            raise ValueError(f"unknown v99 gate mode: {gate_mode}")
        if not (
            score.shape
            == query_valid.shape
            == local_has_evidence.shape
            == real_object_mask.shape
        ):
            raise ValueError("v99 candidate score/mask shapes differ")
        active = query_valid.bool() & local_has_evidence.bool()
        objects = active & real_object_mask.bool()
        frontiers = active & ~real_object_mask.bool()
        object_score = self._class_normalize(score, objects)
        frontier_score = self._class_normalize(score, frontiers)
        class_score = object_score + frontier_score
        if gate_mode == "raw":
            gate = torch.ones_like(class_score)
        elif gate_mode == "off":
            gate = torch.zeros_like(class_score)
        else:
            gate = torch.where(
                real_object_mask.bool(),
                torch.tanh(self.object_logit_gate_raw).to(score.dtype),
                torch.tanh(self.frontier_logit_gate_raw).to(score.dtype),
            )
        return gate * class_score

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.stack(
            (
                torch.tanh(self.object_logit_gate_raw).abs(),
                torch.tanh(self.frontier_logit_gate_raw).abs(),
            )
        ).amax()

    def public_gate_by_type(self) -> Dict[str, torch.Tensor]:
        return {
            "object": torch.tanh(self.object_logit_gate_raw),
            "frontier": torch.tanh(self.frontier_logit_gate_raw),
        }

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        gates = self.public_gate_by_type()
        report.update(
            {
                "architecture": (
                    "v77_candidate_local_ptv3_evidence_with_class_centered_"
                    "direct_frozen_mtu3d_ground_logit_residual_v99"
                ),
                "fusion_site": "after_frozen_mtu3d_ground_head",
                "frozen_layer4_query_path_modified": False,
                "frozen_decision_logits_modified": False,
                "direct_ground_score_source": "v77_candidate_local_point_auxiliary",
                "ground_score_centered_within_candidate_type": True,
                "empty_candidate_evidence_changes_ground_logit": False,
                "object_public_gate": float(gates["object"].detach().cpu()),
                "frontier_public_gate": float(
                    gates["frontier"].detach().cpu()
                ),
                "zero_direct_gates_exact_frozen_baseline": True,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV99System(MTU3DPTV3CandidateMemoryV77System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV99(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        requested_gate_mode = str(point_memory["gate_mode"])
        memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        # Compute the point auxiliary while leaving the frozen query/layer-4
        # path unchanged for raw, public, and off modes alike.  ``score_only``
        # is a true identity path, not ``query + 0 * delta``: the latter would
        # still propagate a non-finite delta into the frozen MTU3D stream.
        memory["gate_mode"] = "score_only"
        output = super()._navigation_forward(data_dict, memory)
        point_score = output["ptv3_aux_ground_logits"]
        valid_score = memory["query_valid"].bool()
        finite_valid = torch.isfinite(point_score) | ~valid_score
        if not bool(finite_valid.all()):
            bad = int((~finite_valid).sum().item())
            total = int(valid_score.sum().item())
            numeric_audit = {}
            for name, value in self.point_memory_adapter.fusion.last_numeric_tensors.items():
                finite = torch.isfinite(value)
                numeric_audit[name] = {
                    "nonfinite": int((~finite).sum().item()),
                    "elements": int(value.numel()),
                    "finite_abs_max": (
                        float(value[finite].detach().float().abs().max().cpu())
                        if bool(finite.any())
                        else None
                    ),
                }
            raise RuntimeError(
                f"v99 point evidence is non-finite for {bad}/{total} valid candidates; "
                f"numeric_audit={numeric_audit}"
            )
        direct_delta = self.point_memory_adapter.direct_ground_delta(
            point_score,
            query_valid=memory["query_valid"],
            local_has_evidence=memory["local_has_evidence"],
            real_object_mask=data_dict["real_obj_pad_masks"],
            gate_mode=requested_gate_mode,
        )
        output["ground_logits"] = output["ground_logits"] + direct_delta
        output["og3d_logits"] = output["ground_logits"]
        output["ptv3_direct_ground_delta"] = direct_delta
        output["ptv3_direct_decision_delta"] = torch.zeros_like(
            output["decision_logits"]
        )
        output["ptv3_internal_query_residual_enabled"] = False
        return output
