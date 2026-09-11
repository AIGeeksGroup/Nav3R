"""Candidate-type-specific zero gates for the v77 PTv3 memory.

V98 changes only the deployed residual gate: real-object and frontier
candidates receive independent zero-initialized scalar gates.  The frozen
PTv3 features, candidate-local attention, semantic masking, insertion point,
and frozen MTU3D path are identical to v77.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import torch

from .mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DCandidateLocalPointMemoryV77,
    MTU3DPTV3CandidateMemoryV77System,
    ObjectAwareAlignedSemanticShellPTV3Attention,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V98_ADAPTER_SCHEMA = (
    "nav3r-mtu3d-ptv3-object-frontier-dual-gate-adapter/v98"
)


class DualTypeGateObjectAwarePTV3Attention(
    ObjectAwareAlignedSemanticShellPTV3Attention
):
    """Reuse v77's raw residual and gate objects/frontiers independently."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        del self._parameters["gate_raw"]
        self.object_gate_raw = torch.nn.Parameter(torch.zeros(()))
        self.frontier_gate_raw = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self, query: torch.Tensor, point_memory: Mapping[str, Any]
    ) -> torch.Tensor:
        query_is_object = point_memory.get("query_is_object")
        if not torch.is_tensor(query_is_object):
            raise KeyError("v98 requires MTU3D's real-object candidate mask")
        if query_is_object.shape != query.shape[:2]:
            raise ValueError("v98 real-object candidate mask shape mismatch")
        requested_gate_mode = str(point_memory["gate_mode"])
        if requested_gate_mode not in {"raw", "public", "off"}:
            raise ValueError(f"unknown v98 gate mode: {requested_gate_mode}")

        raw_memory = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in point_memory.items()
        }
        raw_memory["gate_mode"] = "raw"
        raw_output = super().forward(query, raw_memory)
        delta = raw_output - query
        if requested_gate_mode == "raw":
            candidate_gate = torch.ones_like(query_is_object, dtype=query.dtype)
        elif requested_gate_mode == "off":
            candidate_gate = torch.zeros_like(query_is_object, dtype=query.dtype)
        else:
            object_gate = torch.tanh(self.object_gate_raw).to(query.dtype)
            frontier_gate = torch.tanh(self.frontier_gate_raw).to(query.dtype)
            candidate_gate = torch.where(
                query_is_object.bool(), object_gate, frontier_gate
            )
        return query + candidate_gate.unsqueeze(-1) * delta.to(query.dtype)

    def public_gate(self) -> torch.Tensor:
        return torch.stack(
            (
                torch.tanh(self.object_gate_raw).abs(),
                torch.tanh(self.frontier_gate_raw).abs(),
            )
        ).amax()

    def public_gate_by_type(self) -> Dict[str, torch.Tensor]:
        return {
            "object": torch.tanh(self.object_gate_raw),
            "frontier": torch.tanh(self.frontier_gate_raw),
        }


class MTU3DCandidateLocalPointMemoryV98(MTU3DCandidateLocalPointMemoryV77):
    def __init__(
        self,
        navigation_model: torch.nn.Module,
        *,
        point_feature_dim: int = 1088,
        semantic_feature_dim: int = 768,
        layer_index: int = 2,
        shell_count: int = len(DEFAULT_LOCAL_SHELLS),
        attention_rank: int = 64,
        lora_rank: int = 8,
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
        self.fusion = DualTypeGateObjectAwarePTV3Attention(
            point_feature_dim=point_feature_dim,
            hidden_size=int(source.multihead_attn.embed_dim),
            semantic_feature_dim=semantic_feature_dim,
            shell_count=shell_count,
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        gates = self.fusion.public_gate_by_type()
        report.update(
            {
                "architecture": (
                    "v77_candidate_local_ptv3_attention_with_independent_"
                    "object_frontier_zero_gates_v98"
                ),
                "object_frontier_share_public_gate": False,
                "object_public_gate": float(gates["object"].detach().cpu()),
                "frontier_public_gate": float(
                    gates["frontier"].detach().cpu()
                ),
                "ptv3_attention_and_values_identical_to_v77": True,
            }
        )
        return report


class MTU3DPTV3CandidateMemoryV98System(MTU3DPTV3CandidateMemoryV77System):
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
        self.point_memory_adapter = MTU3DCandidateLocalPointMemoryV98(
            navigation_model,
            point_feature_dim=point_feature_dim,
            semantic_feature_dim=semantic_feature_dim,
            layer_index=layer_index,
            shell_count=len(self.shells),
            attention_rank=attention_rank,
            lora_rank=lora_rank,
        )
