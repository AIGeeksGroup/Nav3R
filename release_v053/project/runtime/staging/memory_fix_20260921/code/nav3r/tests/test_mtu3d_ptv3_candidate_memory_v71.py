from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v71 import (
    MTU3DPTV3CandidateMemoryV71System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v70 import _fixture as _v70_fixture


def _fixture():
    old, batch, cache = _v70_fixture()
    system = MTU3DPTV3CandidateMemoryV71System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        lora_rank=2,
        auxiliary_rank=4,
    )
    return system, batch, cache


def test_v71_zero_ptv3_is_exact_baseline_with_rank_direction_nonzero():
    system, batch, cache = _fixture()
    with torch.no_grad():
        fusion = system.point_memory_adapter.fusion
        fusion.token_attention.gate_raw.fill_(0.7)
        fusion.pool_gate_raw.fill_(0.8)
        fusion.rank_value_direction.fill_(1.0)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v71_navigation_loss_trains_candidate_rank_hidden_direction():
    system, batch, cache = _fixture()
    configure_frozen_candidate_memory_training(system)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    output["ground_logits"].square().mean().backward()
    direction = system.point_memory_adapter.fusion.rank_value_direction
    assert direction.grad is not None
    assert bool(direction.grad.abs().max() > 0)
    assert all(
        parameter.grad is None
        for parameter in system.navigation_model.parameters()
    )


def test_v71_audit_keeps_auxiliary_score_out_of_action_logits():
    system, _, _ = _fixture()
    audit = system.point_memory_adapter.audit()
    assert audit["centered_point_rank_hidden_direction_used"] is True
    assert audit["auxiliary_ranker_directly_added_to_action_logits"] is False
    assert audit["frozen_layer4_and_original_heads_consume_update"] is True
