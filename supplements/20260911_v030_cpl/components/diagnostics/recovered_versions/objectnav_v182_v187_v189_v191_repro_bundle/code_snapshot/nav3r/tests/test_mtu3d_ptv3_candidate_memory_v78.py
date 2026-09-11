from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v78 import (
    MTU3DPTV3CandidateMemoryV78System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _fixture():
    old, batch, cache = _v76_fixture()
    system = MTU3DPTV3CandidateMemoryV78System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    return system, batch, cache


def test_v78_semantic_rank_requires_ptv3_and_real_object_candidate():
    system, batch, _ = _fixture()
    fusion = system.point_memory_adapter.fusion
    semantic = torch.tensor([[2.0, -2.0, 4.0]])
    context = torch.ones(1, 3, 8)
    memory = {"query_is_object": batch["real_obj_pad_masks"]}
    rank = fusion._semantic_rank(
        semantic_aux=semantic,
        context=context,
        point_memory=memory,
        query_valid=torch.tensor([[True, True, False]]),
        has_points=torch.tensor([[True, True, False]]),
    )
    assert rank[0, 0] != 0
    assert rank[0, 1] == 0
    assert rank[0, 2] == 0
    empty = fusion._semantic_rank(
        semantic_aux=semantic,
        context=torch.zeros_like(context),
        point_memory=memory,
        query_valid=torch.tensor([[True, True, False]]),
        has_points=torch.tensor([[True, True, False]]),
    )
    assert torch.count_nonzero(empty) == 0


def test_v78_ptv3_zero_is_exact_frozen_baseline_and_only_bridge_trains():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["semantic_residual_requires_nonzero_ptv3_context"] is True
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), zero_ptv3_backbone(local), baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )

