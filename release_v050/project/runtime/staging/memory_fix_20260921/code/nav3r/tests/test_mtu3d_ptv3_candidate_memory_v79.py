from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v79 import (
    MTU3DPTV3CandidateMemoryV79System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _fixture():
    old, batch, cache = _v76_fixture()
    system = MTU3DPTV3CandidateMemoryV79System(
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


def test_v79_semantic_gate_is_object_only_and_zero_semantics_is_identity_scale():
    system, batch, _ = _fixture()
    fusion = system.point_memory_adapter.fusion
    memory = {"query_is_object": batch["real_obj_pad_masks"]}
    valid = torch.tensor([[True, True, False]])
    points = torch.tensor([[True, True, False]])
    gate = fusion._semantic_content_gate(
        semantic_aux=torch.tensor([[2.0, 0.0, 4.0]]),
        point_memory=memory,
        query_valid=valid,
        has_points=points,
    )
    assert gate[0, 0] != 0
    assert gate[0, 1] == 0
    assert gate[0, 2] == 0
    zero = fusion._semantic_content_gate(
        semantic_aux=torch.zeros(1, 3),
        point_memory=memory,
        query_valid=valid,
        has_points=points,
    )
    assert torch.count_nonzero(zero) == 0


def test_v79_ptv3_zero_is_exact_frozen_baseline_and_only_bridge_trains():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["semantic_path_can_create_update_without_ptv3"] is False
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

