"""Conservative candidate-local PTv3 fusion inside frozen MTU3D.

V105/v108 changed only final logits, so their point branch could improve a
cached grounding row without teaching MTU3D's frozen layer 4 and decision head
how to consume the same evidence.  V152 instead injects the frozen v102
candidate context once after encoder layer 3 and before layer 4.  A small
label-free advantage gate may abstain candidate by candidate; its public scale
is initialized to zero and its reliability bias is conservative.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_type_ranker_v66 import CandidateLocalPTV3TypeRankerV66


V152_ADAPTER_SCHEMA = "nav3r-frozen-v102-mtu3d-advantage-query-fusion/v152"
V152_GATE_FEATURES = (
    "point_candidate_score",
    "frozen_mtu3d_candidate_score",
    "point_top2_margin",
    "frozen_mtu3d_top2_margin",
    "point_mtu3d_top1_agreement",
    "local_point_coverage",
    "mean_reconstruction_confidence",
    "local_semantic_coverage",
    "frozen_mtu3d_decision_margin",
)


def _masked_normalize(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    clean = torch.where(mask, torch.nan_to_num(score.float()), torch.zeros_like(score.float()))
    count = mask.sum(dim=-1, keepdim=True).clamp_min(1).to(clean.dtype)
    centered = torch.where(
        mask,
        clean - clean.sum(dim=-1, keepdim=True) / count,
        torch.zeros_like(clean),
    )
    rms = torch.sqrt(
        centered.square().sum(dim=-1, keepdim=True) / count + 1.0e-12
    )
    return torch.tanh(centered / rms)


def _top2_margin(score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = score.masked_fill(~mask, float("-inf"))
    values = masked.topk(k=min(2, score.shape[-1]), dim=-1).values
    if values.shape[-1] < 2:
        margin = torch.zeros_like(values[..., 0])
    else:
        margin = values[..., 0] - values[..., 1]
    return torch.where(
        mask.sum(dim=-1) >= 2,
        torch.nan_to_num(margin).tanh(),
        torch.zeros_like(margin),
    )


class FrozenV102AdvantageQueryFusionV152(nn.Module):
    """Project frozen point context into layer-3 queries with abstention."""

    def __init__(
        self,
        ranker: CandidateLocalPTV3TypeRankerV66,
        *,
        hidden_size: int = 768,
        bridge_rank: int = 32,
        layer_index: int = 2,
        ranker_checkpoint_sha256: str,
        conservative_reliability_bias: float = -4.0,
    ) -> None:
        super().__init__()
        if layer_index != 2:
            raise ValueError("v152 is predeclared only after MTU3D layer 3")
        if min(hidden_size, bridge_rank) < 1:
            raise ValueError("v152 hidden size and bridge rank must be positive")
        if not ranker_checkpoint_sha256:
            raise ValueError("v152 requires its frozen v102 checkpoint identity")
        self.ranker = ranker
        self.hidden_size = int(hidden_size)
        self.bridge_rank = int(bridge_rank)
        self.layer_index = int(layer_index)
        self.ranker_checkpoint_sha256 = str(ranker_checkpoint_sha256)
        for parameter in self.ranker.parameters():
            parameter.requires_grad = False
        self.ranker.eval()

        self.context_norm = nn.LayerNorm(
            int(self.ranker.rank), elementwise_affine=False
        )
        self.bridge_down = nn.Linear(
            int(self.ranker.rank), self.bridge_rank, bias=False
        )
        self.bridge_up = nn.Linear(
            self.bridge_rank, self.hidden_size, bias=False
        )
        nn.init.normal_(self.bridge_up.weight, mean=0.0, std=0.002)
        self.advantage_weight = nn.Parameter(
            torch.zeros(len(V152_GATE_FEATURES))
        )
        self.advantage_bias = nn.Parameter(
            torch.tensor(float(conservative_reliability_bias))
        )
        self.scale_raw = nn.Parameter(torch.zeros(()))

    def train(self, mode: bool = True) -> "FrozenV102AdvantageQueryFusionV152":
        super().train(mode)
        self.ranker.eval()
        return self

    @staticmethod
    def _optional_scalar(
        point_memory: Mapping[str, Any],
        key: str,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        value = point_memory.get(key)
        if value is None:
            return torch.zeros(mask.shape, device=mask.device, dtype=torch.float32)
        value = torch.as_tensor(value, device=mask.device).float()
        if value.ndim == mask.ndim + 1:
            value = value.squeeze(-1)
        if value.shape != mask.shape:
            raise ValueError(f"v152 {key} shape does not match local mask")
        return torch.nan_to_num(value)

    def _gate_features(
        self,
        point_memory: Mapping[str, Any],
        ranked: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        valid = point_memory["query_valid"].bool()
        evidence = point_memory["local_has_evidence"].bool()
        active = valid & evidence
        point = _masked_normalize(ranked["logits"], active)
        baseline_ground = point_memory.get("baseline_ground_logits")
        baseline_decision = point_memory.get("baseline_decision_logits")
        if not torch.is_tensor(baseline_ground) or not torch.is_tensor(
            baseline_decision
        ):
            raise KeyError("v152 memory lacks same-forward frozen MTU3D logits")
        if baseline_ground.shape != valid.shape:
            raise ValueError("v152 baseline ground logits do not align candidates")
        baseline = _masked_normalize(baseline_ground, valid)
        point_top = point.masked_fill(~active, float("-inf")).argmax(dim=-1)
        baseline_top = baseline.masked_fill(~valid, float("-inf")).argmax(dim=-1)
        agreement = (
            (point_top == baseline_top)
            & active.any(dim=-1)
            & valid.any(dim=-1)
        ).to(point.dtype)

        local_mask = point_memory["local_point_mask"].bool()
        coverage = local_mask.float().mean(dim=-1)
        confidence = self._optional_scalar(
            point_memory, "local_confidence", local_mask
        ).clamp(0.0, 1.0)
        mean_confidence = (
            confidence * local_mask.to(confidence.dtype)
        ).sum(dim=-1) / local_mask.sum(dim=-1).clamp_min(1).to(confidence.dtype)
        semantic_mask = point_memory.get("local_semantic_mask")
        if semantic_mask is None:
            semantic_coverage = torch.zeros_like(coverage)
        else:
            semantic_mask = torch.as_tensor(
                semantic_mask, device=local_mask.device, dtype=torch.bool
            ) & local_mask
            semantic_coverage = semantic_mask.float().sum(dim=-1) / local_mask.sum(
                dim=-1
            ).clamp_min(1).float()
        decision_valid = torch.ones_like(baseline_decision, dtype=torch.bool)
        decision_margin = _top2_margin(
            _masked_normalize(baseline_decision, decision_valid), decision_valid
        )
        point_margin = _top2_margin(point, active)
        baseline_margin = _top2_margin(baseline, valid)
        broadcast = lambda value: value.unsqueeze(-1).expand_as(point)
        features = torch.stack(
            (
                point,
                baseline,
                broadcast(point_margin),
                broadcast(baseline_margin),
                broadcast(agreement),
                coverage,
                mean_confidence,
                semantic_coverage,
                broadcast(decision_margin),
            ),
            dim=-1,
        )
        return features * active.unsqueeze(-1).to(features.dtype)

    def forward(
        self,
        layer_index: int,
        query: torch.Tensor,
        point_memory: Mapping[str, Any],
    ) -> torch.Tensor:
        if int(layer_index) != self.layer_index:
            return query
        gate_mode = str(point_memory.get("gate_mode", "public"))
        if gate_mode not in {"public", "raw", "off"}:
            raise ValueError(f"unknown v152 gate mode: {gate_mode}")
        if "goal_category_index" not in point_memory:
            raise KeyError("v152 point memory lacks official goal category index")
        memory = dict(point_memory)
        with torch.no_grad():
            ranked = self.ranker(
                memory,
                memory["goal_category_index"],
                return_attention=True,
            )
            context = ranked["candidate_context"]
            active = ranked["active"].bool()
            features = self._gate_features(memory, ranked)
        dtype = self.bridge_down.weight.dtype
        delta = self.bridge_up(
            F.gelu(self.bridge_down(self.context_norm(context.to(dtype))))
        )
        reliability = torch.sigmoid(
            (features.to(dtype) * self.advantage_weight.to(dtype)).sum(dim=-1)
            + self.advantage_bias.to(dtype)
        )
        delta = delta * reliability.unsqueeze(-1)
        delta = delta * active.unsqueeze(-1).to(delta.dtype)
        if gate_mode == "raw":
            scale = delta.new_ones(())
        elif gate_mode == "off":
            scale = delta.new_zeros(())
        else:
            scale = torch.tanh(self.scale_raw).to(delta.dtype)
        return query + (scale * delta).to(query.dtype)

    def public_fusion_scale(self) -> torch.Tensor:
        return torch.tanh(self.scale_raw).abs()

    def audit(self) -> Dict[str, Any]:
        return {
            "schema": V152_ADAPTER_SCHEMA,
            "architecture": (
                "frozen_v102_candidate_context_conservative_advantage_gate_"
                "after_layer3_before_layer4_v152"
            ),
            "human_insertion_after_layer": 3,
            "human_insertion_before_layer": 4,
            "insertion_after_zero_based_layer": self.layer_index,
            "insertion_before_zero_based_layer": self.layer_index + 1,
            "insertion_count_per_forward": 1,
            "hidden_size": self.hidden_size,
            "bridge_rank": self.bridge_rank,
            "ranker_checkpoint_sha256": self.ranker_checkpoint_sha256,
            "ranker_frozen": all(
                not parameter.requires_grad for parameter in self.ranker.parameters()
            ),
            "candidate_local_context_used": True,
            "global_scene_pool_used": False,
            "same_forward_frozen_mtu3d_logits_gate_features": True,
            "gate_features": list(V152_GATE_FEATURES),
            "conservative_reliability_bias": float(
                self.advantage_bias.detach().cpu()
            ),
            "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
            "ptv3_backbone_zero_exact_frozen_baseline": True,
            "no_points_exact_frozen_baseline": True,
            "zero_gate_exact_frozen_baseline": True,
            "goal_coordinates_used": False,
            "public_gate": float(torch.tanh(self.scale_raw).detach().cpu()),
        }


class MTU3DPTV3AdvantageQueryFusionV152System(
    MTU3DPTV3CandidateMemoryV32System
):
    """Candidate-memory runtime with a frozen-v102 internal query update."""

    def __init__(
        self,
        point_encoder: nn.Module,
        navigation_model: nn.Module,
        *,
        ranker: CandidateLocalPTV3TypeRankerV66,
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
        self.point_memory_adapter = FrozenV102AdvantageQueryFusionV152(
            ranker,
            hidden_size=int(source_attention.embed_dim),
            bridge_rank=bridge_rank,
            layer_index=layer_index,
            ranker_checkpoint_sha256=ranker_checkpoint_sha256,
        )

    @staticmethod
    def _with_baseline_memory(
        local_memory: Mapping[str, Any],
        baseline_output: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        memory = dict(local_memory)
        for source, target in (
            ("ground_logits", "baseline_ground_logits"),
            ("decision_logits", "baseline_decision_logits"),
        ):
            value = baseline_output.get(source)
            if not torch.is_tensor(value):
                raise KeyError(f"v152 baseline output lacks {source}")
            memory[target] = value.detach()
        return memory

    def _navigation_forward(
        self,
        data_dict: Mapping[str, Any],
        point_memory: dict[str, Any],
    ) -> Dict[str, Any]:
        memory = dict(point_memory)
        if "goal_category_index" not in memory:
            if "nav3r_goal_category_index" not in data_dict:
                raise KeyError("v152 input lacks official ObjectNav category index")
            memory["goal_category_index"] = data_dict[
                "nav3r_goal_category_index"
            ]
        memory["candidate_is_object"] = data_dict["real_obj_pad_masks"].bool()
        return super()._navigation_forward(data_dict, memory)

    def forward_public_from_local_memory(
        self,
        data_dict: Mapping[str, torch.Tensor],
        local_memory: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if baseline_output is None:
            raise ValueError("v152 requires one same-forward frozen MTU3D baseline")
        memory = self._with_baseline_memory(local_memory, baseline_output)
        return super().forward_public_from_local_memory(
            dict(data_dict),
            memory,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )

    def forward_public_from_point_cache(
        self,
        data_dict: Mapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
        gate_mode: str = "public",
    ) -> Dict[str, Any]:
        if baseline_output is None:
            raise ValueError("v152 requires one same-forward frozen MTU3D baseline")
        local = self.prepare_local_memory(
            dict(data_dict), point_cache, gate_mode=gate_mode
        )
        return self.forward_public_from_local_memory(
            data_dict,
            local,
            baseline_output=baseline_output,
            gate_mode=gate_mode,
        )


def configure_frozen_v152_training(
    system: MTU3DPTV3AdvantageQueryFusionV152System,
) -> Dict[str, Any]:
    """Freeze ZPlusM/PTv3/MTU3D/v102; train bridge and abstention gate only."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for parameter in fusion.bridge_down.parameters():
        parameter.requires_grad = True
    for parameter in fusion.bridge_up.parameters():
        parameter.requires_grad = True
    fusion.advantage_weight.requires_grad = True
    fusion.advantage_bias.requires_grad = True
    fusion.scale_raw.requires_grad = True
    trainable = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    if any(
        name.startswith("navigation_model.")
        or name.startswith("point_encoder.")
        or ".ranker." in name
        for name in trainable
    ):
        raise RuntimeError("v152 frozen backbone or point ranker became trainable")
    return {
        "policy": "frozen_sonata_mtu3d_v102_conservative_query_bridge_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
    }
