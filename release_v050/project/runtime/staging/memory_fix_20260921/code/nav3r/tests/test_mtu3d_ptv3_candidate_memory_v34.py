from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    candidate_memory_optimizer_groups,
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v34 import (
    MTU3DPTV3CandidateMemoryV34System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v32 import _fixture as _v32_fixture


def _fixture():
    old, batch, cache = _v32_fixture()
    torch.manual_seed(3401)
    system = MTU3DPTV3CandidateMemoryV34System(
        old.point_encoder,
        old.navigation_model,
        category_probe_weight=torch.randn(2, 16),
        categories=("chair", "bed"),
        probe_checkpoint_sha256="a" * 64,
        point_feature_dim=8,
        semantic_feature_dim=6,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        lora_rank=2,
    )
    batch["nav3r_goal_category_index"] = torch.tensor([0])
    return system, batch, cache


def test_v34_updates_after_layers_three_and_four_only():
    system, batch, cache = _fixture()
    memory = system._point_memory(batch, cache, gate_mode="raw")
    memory["goal_category_index"] = batch["nav3r_goal_category_index"]
    # The shared v32 fixture deliberately gives both valid candidates the
    # same local point tokens.  Make their PTv3 content distinct so this test
    # verifies the late insertion rather than the fixture's symmetry.
    memory["local_backbone_features"][:, 1].mul_(-1.0)
    query = batch["base_query"]
    assert torch.equal(system.point_memory_adapter(0, query, memory), query)
    assert torch.equal(system.point_memory_adapter(1, query, memory), query)
    after_three = system.point_memory_adapter(2, query, memory)
    assert not torch.equal(after_three, query)
    after_four = system.point_memory_adapter(3, after_three, memory)
    assert not torch.equal(after_four, after_three)


def test_v34_zero_ptv3_is_exact_baseline_with_both_gates_open():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.early_token_attention.gate_raw.fill_(0.7)
        system.point_memory_adapter.fusion.late_gate_raw.fill_(0.8)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["ptv3_candidate_memory_audit"][
        "base_mtu3d_and_original_heads_frozen"
    ] is True


def test_v34_frozen_probe_changes_with_official_category_and_never_gets_gradient():
    system, batch, cache = _fixture()
    configure_frozen_candidate_memory_training(system)
    baseline = system.navigation_model(dict(batch))
    first = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )["ptv3_aux_ground_logits"]
    changed = dict(batch)
    changed["nav3r_goal_category_index"] = torch.tensor([1])
    second = system.forward_from_point_cache(
        changed, cache, baseline_output=baseline
    )["ptv3_aux_ground_logits"]
    assert not torch.equal(first, second)
    assert "frozen_category_probe_weight" not in dict(system.named_parameters())
    assert system.point_memory_adapter.fusion.frozen_category_probe_weight.grad is None


def test_v34_raw_frozen_head_loss_trains_late_rank2_lora_only_not_mtu3d():
    system, batch, cache = _fixture()
    configure_frozen_candidate_memory_training(system)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    output["ptv3_raw_ground_logits"].square().mean().backward()
    fusion = system.point_memory_adapter.fusion
    assert fusion.late_lora_down.weight.grad is not None
    assert fusion.late_lora_up.weight.grad is not None
    assert all(parameter.grad is None for parameter in system.navigation_model.parameters())


def test_v34_both_zero_exact_gates_use_the_gate_learning_rate_group():
    system, _, _ = _fixture()
    configure_frozen_candidate_memory_training(system)
    groups = candidate_memory_optimizer_groups(
        system, adapter_lr=1.0e-4, gate_lr=5.0e-4
    )
    gate_ids = {
        id(parameter)
        for group in groups
        if group["name"] == "zero_exact_gate"
        for parameter in group["params"]
    }
    fusion = system.point_memory_adapter.fusion
    assert id(fusion.early_token_attention.gate_raw) in gate_ids
    assert id(fusion.late_gate_raw) in gate_ids
