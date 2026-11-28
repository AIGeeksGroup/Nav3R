from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v70 import (
    MTU3DPTV3CandidateMemoryV70System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v32 import _fixture as _v32_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    shuffle_coordinates,
    shuffle_semantics,
)


def _fixture():
    old, batch, cache = _v32_fixture()
    system = MTU3DPTV3CandidateMemoryV70System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        lora_rank=2,
        auxiliary_rank=4,
    )
    # V70 requires same-source semantics in the frozen MTU3D hidden space.
    batch["mv_seg_fts"] = torch.randn(1, 5, 8)
    batch["ptv3_segment_semantic_features"] = batch["mv_seg_fts"]
    return system, batch, cache


def _forward(system, batch, local):
    baseline = system.navigation_model(dict(batch))
    return system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )


def test_v70_zero_ptv3_is_exact_baseline_with_both_gates_open():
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


def test_v70_auxiliary_candidate_score_depends_on_metric_shell_assignment():
    system, batch, cache = _fixture()
    local = system.prepare_local_memory(batch, cache)
    original = _forward(system, batch, local)["ptv3_aux_ground_logits"]
    shuffled = _forward(system, batch, shuffle_coordinates(local))[
        "ptv3_aux_ground_logits"
    ]
    assert not torch.equal(original, shuffled)


def test_v70_auxiliary_candidate_score_depends_on_same_source_semantics():
    system, batch, cache = _fixture()
    local = system.prepare_local_memory(batch, cache)
    original = _forward(system, batch, local)["ptv3_aux_ground_logits"]
    shuffled = _forward(system, batch, shuffle_semantics(local))[
        "ptv3_aux_ground_logits"
    ]
    assert not torch.equal(original, shuffled)


def test_v70_only_adapter_trains_and_audit_declares_structured_value_path():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["coordinate_structure_must_enter_shell_membership"] is True
    assert audit["same_source_semantics_multiply_ptv3_values"] is True
    assert audit["global_point_pool_used"] is False
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )
    local = system.prepare_local_memory(batch, cache)
    output = _forward(system, batch, local)
    output["ground_logits"].square().mean().backward()
    assert system.point_memory_adapter.fusion.point_lora_up.weight.grad is not None
    assert all(
        parameter.grad is None
        for parameter in system.navigation_model.parameters()
    )
