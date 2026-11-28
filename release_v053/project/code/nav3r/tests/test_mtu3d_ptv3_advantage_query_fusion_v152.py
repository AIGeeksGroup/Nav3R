from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_advantage_query_fusion_v152 import (
    FrozenV102AdvantageQueryFusionV152,
    V152_ADAPTER_SCHEMA,
)


class _FrozenRanker(nn.Module):
    rank = 4
    categories = ["chair"]

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, memory, category, return_attention=False):
        del category, return_attention
        context = memory["local_backbone_features"].mean(dim=-2)[..., : self.rank]
        active = memory["query_valid"].bool() & memory["local_has_evidence"].bool()
        logits = context.sum(dim=-1) * active.to(context.dtype)
        return {
            "candidate_context": context,
            "active": active,
            "logits": logits,
        }

    def audit(self):
        return {"schema": "test-frozen-ranker"}


def _memory(*, backbone_zero: bool = False):
    backbone = torch.tensor(
        [[[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
          [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]]
    )
    if backbone_zero:
        backbone.zero_()
    mask = torch.ones((1, 2, 2), dtype=torch.bool)
    return {
        "goal_category_index": torch.tensor([0]),
        "query_valid": torch.tensor([[True, True]]),
        "local_has_evidence": torch.tensor([[True, True]]),
        "local_point_mask": mask,
        "local_semantic_mask": mask,
        "local_confidence": torch.ones((1, 2, 2)),
        "local_backbone_features": backbone,
        "baseline_ground_logits": torch.tensor([[0.2, 0.1]]),
        "baseline_decision_logits": torch.tensor([[0.3, 0.7]]),
        "gate_mode": "public",
    }


def _fusion():
    return FrozenV102AdvantageQueryFusionV152(
        _FrozenRanker(),
        hidden_size=4,
        bridge_rank=2,
        ranker_checkpoint_sha256="frozen-v102-test",
    )


def test_v152_public_initialization_and_off_mode_are_exact_identity():
    fusion = _fusion()
    query = torch.randn(1, 2, 4)
    assert torch.equal(fusion(2, query, _memory()), query)
    memory = _memory()
    memory["gate_mode"] = "off"
    fusion.scale_raw.data.fill_(1.0)
    assert torch.equal(fusion(2, query, memory), query)


def test_v152_raw_point_context_changes_query_but_ptv3_zero_cannot():
    torch.manual_seed(3)
    fusion = _fusion()
    query = torch.randn(1, 2, 4)
    memory = _memory()
    memory["gate_mode"] = "raw"
    changed = fusion(2, query, memory)
    assert not torch.equal(changed, query)
    zero = _memory(backbone_zero=True)
    zero["gate_mode"] = "raw"
    assert torch.equal(fusion(2, query, zero), query)


def test_v152_frozen_ranker_and_architecture_audit():
    fusion = _fusion()
    assert all(not parameter.requires_grad for parameter in fusion.ranker.parameters())
    report = fusion.audit()
    assert report["schema"] == V152_ADAPTER_SCHEMA
    assert report["original_frozen_mtu3d_layer4_and_heads_consume_update"] is True
    assert report["same_forward_frozen_mtu3d_logits_gate_features"] is True
    assert report["global_scene_pool_used"] is False

