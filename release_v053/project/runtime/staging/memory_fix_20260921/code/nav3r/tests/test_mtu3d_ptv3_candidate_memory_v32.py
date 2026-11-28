from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    candidate_memory_optimizer_groups,
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v32 import (
    MTU3DPTV3CandidateMemoryV32System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory import (
    _FakeMTU3D,
    _FakePointEncoder,
)


def _fixture():
    torch.manual_seed(3201)
    system = MTU3DPTV3CandidateMemoryV32System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        semantic_feature_dim=6,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        "mtu3d_goal_tokens": torch.randn(1, 4, 8),
        "mtu3d_goal_valid": torch.tensor([[True, True, True, False]]),
        "mv_seg_fts": torch.randn(1, 5, 6),
        "seg_center": torch.tensor(
            [[[0.1, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0],
              [1.3, 0.0, 0.0], [2.6, 0.0, 0.0]]]
        ),
        "mv_seg_pad_masks": torch.ones(1, 5, dtype=torch.bool),
    }
    batch["ptv3_segment_locs"] = torch.cat(
        (batch["seg_center"], torch.full((1, 5, 3), 0.5)), dim=-1
    )
    batch["ptv3_segment_semantic_features"] = batch["mv_seg_fts"]
    batch["ptv3_segment_valid"] = batch["mv_seg_pad_masks"]
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": batch["seg_center"][0].clone(),
        "highres_confidence": torch.tensor([[0.9], [0.8], [0.7], [0.6], [0.5]]),
    }
    return system, batch, cache


def test_v32_injects_only_after_third_layer_and_uses_frozen_fourth_layer():
    system, batch, cache = _fixture()
    memory = system._point_memory(batch, cache, gate_mode="raw")
    query = batch["base_query"]
    assert torch.equal(system.point_memory_adapter(0, query, memory), query)
    assert torch.equal(system.point_memory_adapter(1, query, memory), query)
    assert not torch.equal(system.point_memory_adapter(2, query, memory), query)
    assert torch.equal(system.point_memory_adapter(3, query, memory), query)
    audit = system.point_memory_adapter.audit()
    assert audit["human_insertion_after_layer"] == 3
    assert audit["human_insertion_before_layer"] == 4
    assert audit["frozen_layer4_and_original_heads_consume_update"] is True


def test_v32_zero_public_gate_is_exact_baseline():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v32_zero_ptv3_is_exact_baseline_with_open_gate_and_semantics():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    assert bool(local["local_semantic_mask"].any())
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v32_auxiliary_fields_condition_but_cannot_replace_ptv3_value():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    first = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )["ground_logits"]
    changed = {key: value.clone() if torch.is_tensor(value) else value for key, value in local.items()}
    changed["local_semantic_features"] = torch.flip(
        changed["local_semantic_features"], dims=(2,)
    )
    second = system.forward_public_from_local_memory(
        dict(batch), changed, baseline_output=baseline
    )["ground_logits"]
    assert not torch.equal(first, second)
    changed["local_backbone_features"].zero_()
    zero_value = system.forward_public_from_local_memory(
        dict(batch), changed, baseline_output=baseline
    )["ground_logits"]
    assert torch.equal(zero_value, baseline["ground_logits"])


def test_v32_only_adapter_is_trainable_and_frozen_mtu3d_gets_no_gradient():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    assert report["architecture_audit"]["attention_value_source"] == (
        "frozen_ptv3_backbone_only"
    )
    assert all(not parameter.requires_grad for parameter in system.navigation_model.parameters())
    assert all(not parameter.requires_grad for parameter in system.point_encoder.parameters())
    groups = candidate_memory_optimizer_groups(system)
    assert [group["name"] for group in groups] == [
        "candidate_local_adapter",
        "zero_exact_gate",
    ]
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    loss = output["ground_logits"].square().mean()
    loss = loss + output["ptv3_raw_ground_logits"].square().mean()
    loss.backward()
    assert system.point_memory_adapter.fusion.gate_raw.grad is not None
    assert system.point_memory_adapter.fusion.point_value_projector.weight.grad is not None
    assert all(parameter.grad is None for parameter in system.navigation_model.parameters())
