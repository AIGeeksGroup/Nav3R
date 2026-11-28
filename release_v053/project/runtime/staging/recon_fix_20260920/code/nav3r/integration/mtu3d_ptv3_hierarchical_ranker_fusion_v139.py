"""Inject a causally validated frozen v107 PTv3 ranker inside frozen MTU3D.

V139 keeps the high-resolution, candidate-local v107 point representation
frozen and learns only a rank-32 projection plus one zero-initialized gate.
The projected candidate context is inserted once after MTU3D layer 3 and is
then consumed by the frozen layer 4 and original task heads.  No global point
pool, target coordinates, or direct test-time teacher signal is used.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from .mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    PretrainedPTV3RankerQueryFusionV44,
    embed_frozen_v43_ranker,
    tensor_state_sha256,
)
from .mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from .ptv3_candidate_local import DEFAULT_LOCAL_SHELLS
from .ptv3_candidate_max_type_ranker_v107 import (
    CandidateLocalPTV3MaxTypeRankerV107,
)


V139_ADAPTER_SCHEMA = (
    "nav3r-candidate-local-hierarchical-ptv3-mtu3d-query-adapter/v139"
)
V139_EMBEDDED_RANKER_SCHEMA = (
    "nav3r-v139-embedded-frozen-v107-ranker/v1"
)


def embed_frozen_v107_ranker(
    ranker: CandidateLocalPTV3MaxTypeRankerV107,
    *,
    source_checkpoint_sha256: str,
) -> Dict[str, Any]:
    payload = embed_frozen_v43_ranker(
        ranker,
        source_checkpoint_sha256=source_checkpoint_sha256,
    )
    if ranker.audit().get("schema") != (
        "nav3r-candidate-local-ptv3-max-type-ranker/v107"
    ):
        raise ValueError("v139 requires the v107 max-type ranker")
    payload["schema"] = V139_EMBEDDED_RANKER_SCHEMA
    payload["ranker_variant"] = "v107_max_type_hierarchical"
    return payload


class HierarchicalPretrainedPTV3RankerQueryFusionV139(
    PretrainedPTV3RankerQueryFusionV44
):
    def __init__(
        self,
        ranker: CandidateLocalPTV3MaxTypeRankerV107,
        **kwargs: Any,
    ) -> None:
        if ranker.audit().get("schema") != (
            "nav3r-candidate-local-ptv3-max-type-ranker/v107"
        ):
            raise ValueError("v139 fusion requires an audited v107 ranker")
        super().__init__(ranker, **kwargs)

    def audit(self) -> Dict[str, Any]:
        report = super().audit()
        report.update(
            {
                "architecture": (
                    "frozen_causally_validated_v107_candidate_context_rank32_"
                    "query_residual_after_layer3_before_layer4_v139"
                ),
                "source_ranker_variant": "v107_max_type_hierarchical",
                "source_ranker_context_dim": int(self.ranker.rank),
                "source_ranker_candidate_type_conditioning_used": True,
                "source_ranker_goal_conditioning_used": True,
                "source_ranker_coordinates_and_semantics_select_frozen_ptv3_values": True,
                "frozen_layer4_and_original_heads_consume_update": True,
                "ptv3_backbone_zero_exact_frozen_mtu3d": True,
            }
        )
        return report


class MTU3DPTV3HierarchicalRankerFusionV139System(
    MTU3DPTV3CandidateMemoryV32System
):
    def __init__(
        self,
        point_encoder: torch.nn.Module,
        navigation_model: torch.nn.Module,
        *,
        ranker: CandidateLocalPTV3MaxTypeRankerV107,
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
        self.point_memory_adapter = HierarchicalPretrainedPTV3RankerQueryFusionV139(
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
        if "goal_category_index" not in point_memory:
            if "nav3r_goal_category_index" not in data_dict:
                raise KeyError("v139 batch lacks official goal category index")
            point_memory = dict(point_memory)
            point_memory["goal_category_index"] = data_dict[
                "nav3r_goal_category_index"
            ]
        return super()._navigation_forward(data_dict, point_memory)


def configure_frozen_v139_training(
    system: MTU3DPTV3HierarchicalRankerFusionV139System,
) -> Dict[str, Any]:
    for parameter in system.parameters():
        parameter.requires_grad = False
    fusion = system.point_memory_adapter
    for parameter in fusion.bridge_down.parameters():
        parameter.requires_grad = True
    for parameter in fusion.bridge_up.parameters():
        parameter.requires_grad = True
    fusion.gate_raw.requires_grad = True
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
        raise RuntimeError("v139 frozen MTU3D/PTv3/ranker boundary drifted")
    if not trainable or not all(
        name.startswith("point_memory_adapter.bridge_")
        or name == "point_memory_adapter.gate_raw"
        for name in trainable
    ):
        raise RuntimeError("v139 exposes unexpected trainable parameters")
    return {
        "policy": "frozen_sonata_mtu3d_v132_and_v107_ranker_bridge_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "trainable_names": trainable,
        "architecture_audit": fusion.audit(),
        "initial_trainable_state_sha256": tensor_state_sha256(
            {
                name: parameter.detach()
                for name, parameter in system.named_parameters()
                if parameter.requires_grad
            }
        ),
    }
