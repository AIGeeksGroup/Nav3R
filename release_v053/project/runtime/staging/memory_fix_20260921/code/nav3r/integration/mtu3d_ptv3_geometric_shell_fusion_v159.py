"""Bridge frozen v140 candidate geometry into frozen MTU3D layer 3 -> 4.

V140 establishes that correct candidate-local geometry changes held-out-train
ranking.  V159 preserves that result online by keeping both v140's combined
candidate context and its separately exposed geometric context.  Each stream
has an independent bias-free low-rank projection and zero-initialized scalar
gate.  The update is applied once after MTU3D encoder layer 3; frozen layer 4
and the original task heads consume the modified per-candidate queries.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .mtu3d_ptv3_pretrained_ranker_fusion_v44 import tensor_state_sha256
from .ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS


V159_ADAPTER_SCHEMA = (
    "nav3r-candidate-local-geometric-shell-ptv3-mtu3d-query-adapter/v159"
)
V159_EMBEDDED_RANKER_SCHEMA = (
    "nav3r-v159-embedded-frozen-v140-geometric-shell-ranker/v1"
)
V140_AUDIT_SCHEMA = (
    "nav3r-candidate-local-ptv3-geometric-shell-ranker/v140"
)


def embed_frozen_v140_ranker(
    ranker: CandidateLocalPTV3GeometricShellRankerV140,
    *,
    source_checkpoint_sha256: str,
) -> Dict[str, Any]:
    if ranker.audit().get("schema") != V140_AUDIT_SCHEMA:
        raise ValueError("v159 requires an audited v140 geometric-shell ranker")
    if not source_checkpoint_sha256:
        raise ValueError("v159 embedded ranker requires its checkpoint identity")
    state = {
        name: value.detach().cpu().clone()
        for name, value in ranker.state_dict().items()
    }
    return {
        "schema": V159_EMBEDDED_RANKER_SCHEMA,
        "ranker_variant": "v140_geometric_shell_hierarchical",
        "source_checkpoint_sha256": str(source_checkpoint_sha256),
        "state_dict_sha256": tensor_state_sha256(state),
        "state_dict": state,
        "categories": list(ranker.categories),
        "point_feature_dim": int(ranker.point_feature_dim),
        "semantic_feature_dim": int(ranker.semantic_feature_dim),
        "rank": int(ranker.rank),
        "heads": int(ranker.num_heads),
        "geometry_rank": int(ranker.geometry_rank),
        "model_audit": ranker.audit(),
    }


def load_embedded_frozen_v140_ranker(
    payload: Mapping[str, Any],
) -> CandidateLocalPTV3GeometricShellRankerV140:
    if payload.get("schema") != V159_EMBEDDED_RANKER_SCHEMA:
        raise ValueError("v159 embedded ranker schema mismatch")
    if payload.get("ranker_variant") != "v140_geometric_shell_hierarchical":
        raise ValueError("v159 embedded ranker variant drifted")
    state = payload.get("state_dict")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("v159 embedded ranker has no tensor state")
    if tensor_state_sha256(state) != payload.get("state_dict_sha256"):
        raise ValueError("v159 embedded ranker tensor hash mismatch")
    if not str(payload.get("source_checkpoint_sha256", "")):
        raise ValueError("v159 embedded ranker lacks source identity")
    ranker = CandidateLocalPTV3GeometricShellRankerV140(
        categories=[str(value) for value in payload["categories"]],
        point_feature_dim=int(payload["point_feature_dim"]),
        semantic_feature_dim=int(payload["semantic_feature_dim"]),
        rank=int(payload["rank"]),
        num_heads=int(payload["heads"]),
        geometry_rank=int(payload["geometry_rank"]),
    )
    ranker.load_state_dict(state, strict=True)
    ranker.eval()
    for parameter in ranker.parameters():
        parameter.requires_grad = False
    if ranker.audit() != payload.get("model_audit"):
        raise ValueError("v159 embedded ranker architecture audit drift")
    return ranker


class GeometricShellQueryFusionV159(nn.Module):
    """Two-stream, per-candidate query bridge for frozen v140 contexts."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3GeometricShellRankerV140,
        *,
        hidden_size: int = 768,
        bridge_rank: int = 32,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
    ) -> None:
        super().__init__()
        if ranker.audit().get("schema") != V140_AUDIT_SCHEMA:
            raise ValueError("v159 fusion requires an audited v140 ranker")
        if layer_index != 2:
            raise ValueError("v159 is predeclared only after MTU3D layer 3")
        if min(hidden_size, bridge_rank) < 1:
            raise ValueError("v159 hidden size and bridge rank must be positive")
        if not ranker_checkpoint_sha256:
            raise ValueError("v159 requires the frozen v140 checkpoint identity")
        self.ranker = ranker
        self.hidden_size = int(hidden_size)
        self.bridge_rank = int(bridge_rank)
        self.layer_index = int(layer_index)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()

        context_dim = int(self.ranker.rank)
        self.combined_norm = nn.LayerNorm(context_dim, elementwise_affine=False)
        self.combined_down = nn.Linear(context_dim, self.bridge_rank, bias=False)
        self.combined_up = nn.Linear(self.bridge_rank, self.hidden_size, bias=False)
        self.geometry_norm = nn.LayerNorm(context_dim, elementwise_affine=False)
        self.geometry_down = nn.Linear(context_dim, self.bridge_rank, bias=False)
        self.geometry_up = nn.Linear(self.bridge_rank, self.hidden_size, bias=False)
        nn.init.normal_(self.combined_up.weight, mean=0.0, std=0.002)
        nn.init.normal_(self.geometry_up.weight, mean=0.0, std=0.002)
        self.combined_gate_raw = nn.Parameter(torch.zeros(()))
        self.geometry_gate_raw = nn.Parameter(torch.zeros(()))
        self._last_forward_audit: Dict[str, Any] = {}

    def train(self, mode: bool = True) -> "GeometricShellQueryFusionV159":
        super().train(mode)
        self.ranker.eval()
        return self

    @staticmethod
    def _quality(point_memory: Mapping[str, Any]) -> torch.Tensor:
        mask = point_memory["local_point_mask"].bool()
        active = point_memory["query_valid"].bool() & mask.any(dim=-1)
        confidence = point_memory.get("local_confidence")
        if confidence is None:
            confidence_value = mask.to(torch.float32)
        else:
            confidence_value = torch.nan_to_num(
                torch.as_tensor(confidence, device=mask.device).float()
            )
            if confidence_value.ndim == mask.ndim + 1:
                confidence_value = confidence_value.squeeze(-1)
            if confidence_value.shape != mask.shape:
                raise ValueError("v159 confidence shape does not match local points")
            confidence_value = confidence_value.clamp(0.0, 1.0)
        mean_confidence = (
            confidence_value * mask.to(confidence_value.dtype)
        ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1).to(confidence_value.dtype)
        coverage = mask.float().mean(dim=-1).sqrt()
        return (0.5 + 0.5 * mean_confidence) * coverage * active.to(coverage.dtype)

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) != self.layer_index:
            return query
        if "goal_category_index" not in point_memory:
            raise KeyError("v159 point memory lacks official goal category index")
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v159 gate mode: {gate_mode}")
        with torch.no_grad():
            ranked = self.ranker(
                point_memory,
                point_memory["goal_category_index"],
                return_attention=True,
            )
            combined = ranked["candidate_context"]
            geometry = ranked["geometric_candidate_context"]
            active = ranked["active"].bool()
            geometry_active = ranked["geometric_candidate_active"].bool()
        dtype = self.combined_down.weight.dtype
        combined_delta = self.combined_up(
            F.gelu(self.combined_down(self.combined_norm(combined.to(dtype))))
        )
        geometry_delta = self.geometry_up(
            F.gelu(self.geometry_down(self.geometry_norm(geometry.to(dtype))))
        )
        quality = self._quality(point_memory).to(
            device=query.device, dtype=dtype
        )
        combined_delta = (
            combined_delta
            * quality.unsqueeze(-1)
            * active.unsqueeze(-1).to(dtype)
        )
        geometry_delta = (
            geometry_delta
            * quality.unsqueeze(-1)
            * geometry_active.unsqueeze(-1).to(dtype)
        )
        if gate_mode == "raw":
            combined_gate = combined_delta.new_ones(())
            geometry_gate = geometry_delta.new_ones(())
        elif gate_mode == "off":
            combined_gate = combined_delta.new_zeros(())
            geometry_gate = geometry_delta.new_zeros(())
        else:
            combined_gate = torch.tanh(self.combined_gate_raw).to(dtype)
            geometry_gate = torch.tanh(self.geometry_gate_raw).to(dtype)
        delta = combined_gate * combined_delta + geometry_gate * geometry_delta
        with torch.no_grad():
            absolute = delta.detach().abs()
            self._last_forward_audit = {
                "gate_mode": gate_mode,
                "active_candidate_count": int(active.sum().detach().cpu()),
                "geometric_active_candidate_count": int(
                    geometry_active.sum().detach().cpu()
                ),
                "combined_context_l2_mean": float(
                    combined.detach().float().norm(dim=-1).mean().cpu()
                ),
                "geometric_context_l2_mean": float(
                    geometry.detach().float().norm(dim=-1).mean().cpu()
                ),
                "combined_query_delta_max_abs": float(
                    (combined_gate * combined_delta).detach().abs().max().cpu()
                ),
                "geometric_query_delta_max_abs": float(
                    (geometry_gate * geometry_delta).detach().abs().max().cpu()
                ),
                "total_query_delta_max_abs": float(absolute.max().cpu()),
                "total_query_delta_nonzero_fraction": float(
                    (absolute > 0).float().mean().cpu()
                ),
            }
        return query + delta.to(query.dtype)

    def last_forward_audit(self) -> Dict[str, Any]:
        return dict(self._last_forward_audit)

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.maximum(
            torch.tanh(self.combined_gate_raw).abs(),
            torch.tanh(self.geometry_gate_raw).abs(),
        )

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V159_ADAPTER_SCHEMA,
            "architecture": (
                "frozen_v140_combined_and_geometric_candidate_context_"
                "independent_rank32_query_bridges_after_layer3_before_layer4_v159"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_after_zero_based_layer": self.layer_index,
            "insertion_before_zero_based_layer": self.layer_index + 1,
            "insertion_count_per_forward": 1,
            "hidden_size": self.hidden_size,
            "bridge_rank_per_stream": self.bridge_rank,
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "ranker_audit": self.ranker.audit(),
            "candidate_local_combined_context_used": True,
            "candidate_local_geometric_context_used": True,
            "per_candidate_features_preserved": True,
            "global_scene_pool_used": False,
            "point_tokens_appended_to_mtu3d_mv": False,
            "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
            "quality_gate_source": "fixed_confidence_times_sqrt_token_coverage",
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "zero_gate_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "public_combined_gate": float(
                torch.tanh(self.combined_gate_raw).detach().cpu()
            ),
            "public_geometry_gate": float(
                torch.tanh(self.geometry_gate_raw).detach().cpu()
            ),
            "last_forward_audit": self.last_forward_audit(),
        }


class MTU3DPTV3GeometricShellFusionV159System(
    MTU3DPTV3CandidateMemoryV32System
):
    """Candidate-memory runtime with the frozen-v140 two-stream bridge."""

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
        bridge_rank: int = 32,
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
        self.point_memory_adapter = GeometricShellQueryFusionV159(
            ranker,
            hidden_size=int(source_attention.embed_dim),
            bridge_rank=bridge_rank,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        memory = dict(point_memory)
        if "goal_category_index" not in memory:
            if "nav3r_goal_category_index" not in data_dict:
                raise KeyError("v159 batch lacks official ObjectNav category index")
            memory["goal_category_index"] = data_dict[
                "nav3r_goal_category_index"
            ]
        memory["candidate_is_object"] = data_dict["real_obj_pad_masks"].bool()
        return super()._navigation_forward(data_dict, memory)


def configure_frozen_v159_training(
    system: MTU3DPTV3GeometricShellFusionV159System,
) -> Dict[str, Any]:
    """Freeze ZPlusM/PTv3/v140/MTU3D and train the two bridges and gates."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for module in (
        fusion.combined_down,
        fusion.combined_up,
        fusion.geometry_down,
        fusion.geometry_up,
    ):
        for parameter in module.parameters():
            parameter.requires_grad = True
    fusion.combined_gate_raw.requires_grad = True
    fusion.geometry_gate_raw.requires_grad = True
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
        raise RuntimeError("v159 frozen backbone or v140 ranker became trainable")
    allowed = (
        "point_memory_adapter.combined_",
        "point_memory_adapter.geometry_",
    )
    if not trainable or not all(name.startswith(allowed) for name in trainable):
        raise RuntimeError("v159 exposes unexpected trainable parameters")
    return {
        "policy": (
            "frozen_sonata_mtu3d_and_v140_two_stream_query_bridge_only"
        ),
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
    }
