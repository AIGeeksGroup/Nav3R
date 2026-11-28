from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v76 import (
    MTU3DPTV3CandidateMemoryV76System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v32 import _fixture as _v32_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    shuffle_coordinates,
    shuffle_semantics,
    zero_ptv3_backbone,
    zero_semantics,
)


def _fixture():
    old, batch, cache = _v32_fixture()
    old.navigation_model.mv_encoder = nn.Sequential(
        nn.Linear(6, 8), nn.LayerNorm(8)
    )
    system = MTU3DPTV3CandidateMemoryV76System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    return system, batch, cache


def _forward(system, batch, local, *, gate_mode="raw"):
    baseline = system.navigation_model(dict(batch))
    return system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode=gate_mode
    )


def test_v76_aligns_semantics_with_frozen_mtu3d_and_zero_has_no_bias_evidence():
    system, batch, cache = _fixture()
    local = system.prepare_local_memory(batch, cache)
    aligned = system._align_local_semantics(local)
    assert aligned["local_semantic_features"].shape[-1] == 8
    assert aligned["local_semantic_feature_source"].endswith("mtu3d_mv_encoder")
    empty = system._align_local_semantics(zero_semantics(local))
    assert not bool(empty["local_semantic_mask"].any())
    assert torch.count_nonzero(empty["local_semantic_features"]) == 0


def test_v76_ptv3_zero_is_exact_frozen_baseline_with_open_gate():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), zero_ptv3_backbone(local), baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.count_nonzero(output["ptv3_aux_ground_logits"][:, :2]) == 0


def test_v76_semantic_and_coordinate_binding_change_candidate_evidence():
    system, batch, cache = _fixture()
    local = system.prepare_local_memory(batch, cache)
    correct = _forward(system, batch, local)
    semantic = _forward(system, batch, shuffle_semantics(local, seed=19))
    coordinate = _forward(system, batch, shuffle_coordinates(local, seed=23))
    assert not torch.equal(
        correct["ptv3_semantic_aux_ground_logits"],
        semantic["ptv3_semantic_aux_ground_logits"],
    )
    assert not torch.equal(correct["ptv3_aux_ground_logits"], semantic["ptv3_aux_ground_logits"])
    assert not torch.equal(correct["ptv3_aux_ground_logits"], coordinate["ptv3_aux_ground_logits"])
    assert not torch.equal(correct["ground_logits"], semantic["ground_logits"])
    assert not torch.equal(correct["ground_logits"], coordinate["ground_logits"])


def test_v76_only_bridge_trains_and_semantic_aux_reaches_semantic_projection():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["semantic_features_preencoded_by_frozen_mtu3d_mv_encoder"] is True
    assert audit["attention_value_source"] == "frozen_ptv3_backbone_only_bias_free"
    assert all(not parameter.requires_grad for parameter in system.navigation_model.parameters())
    local = system.prepare_local_memory(batch, cache)
    output = _forward(system, batch, local)
    loss = output["ptv3_semantic_aux_ground_logits"][:, :2].square().mean()
    loss.backward()
    fusion = system.point_memory_adapter.fusion
    assert fusion.semantic_key.weight.grad is not None
    assert fusion.query_key.weight.grad is not None
    assert fusion.goal_key.weight.grad is not None
    assert fusion.point_value.weight.grad is None
    assert all(parameter.grad is None for parameter in system.navigation_model.parameters())
