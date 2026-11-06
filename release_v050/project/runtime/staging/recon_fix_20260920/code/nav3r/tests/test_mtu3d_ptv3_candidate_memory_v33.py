from __future__ import annotations

import torch
import torch.nn.functional as F

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v33 import (
    MTU3DPTV3CandidateMemoryV33System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v32 import _fixture as _v32_fixture


def _fixture():
    old, batch, cache = _v32_fixture()
    system = MTU3DPTV3CandidateMemoryV33System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=6,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        lora_rank=2,
        auxiliary_rank=4,
    )
    return system, batch, cache


def test_v33_zero_ptv3_is_exact_baseline_with_both_gates_open():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.token_attention.gate_raw.fill_(0.7)
        system.point_memory_adapter.fusion.pool_gate_raw.fill_(0.8)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    audit = output["ptv3_candidate_memory_audit"]
    assert audit["attention_value_source"] == "frozen_ptv3_backbone_only"
    assert audit["lora_rank"] == 2


def test_v33_auxiliary_ranker_receives_supervision_but_is_not_action_logit():
    system, batch, cache = _fixture()
    configure_frozen_candidate_memory_training(system)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    auxiliary = output["ptv3_aux_ground_logits"]
    assert auxiliary.shape == output["ground_logits"].shape
    assert auxiliary.data_ptr() != output["ground_logits"].data_ptr()
    loss = F.cross_entropy(auxiliary, torch.tensor([0]))
    loss.backward()
    assert system.point_memory_adapter.fusion.point_rank_projector.weight.grad is not None
    assert system.point_memory_adapter.fusion.goal_rank_projector.weight.grad is not None
    assert all(parameter.grad is None for parameter in system.navigation_model.parameters())


def test_v33_raw_navigation_loss_trains_rank8_point_lora():
    system, batch, cache = _fixture()
    configure_frozen_candidate_memory_training(system)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    loss = output["ptv3_raw_ground_logits"].square().mean()
    loss.backward()
    assert system.point_memory_adapter.fusion.point_lora_down.weight.grad is not None
    assert system.point_memory_adapter.fusion.point_lora_up.weight.grad is not None

