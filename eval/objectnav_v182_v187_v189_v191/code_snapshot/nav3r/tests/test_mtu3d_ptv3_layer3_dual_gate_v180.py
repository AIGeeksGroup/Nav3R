from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_layer3_dual_gate_v180 import (
    MTU3DPTV3Layer3DualGateV180System,
    V180_GATE_PARAMETER_FRAGMENTS,
    configure_v180_gate_training,
    configure_v180_source_training,
    load_frozen_v180_source,
    v180_source_state,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _fixture():
    old, batch, cache = _v76_fixture()
    system = MTU3DPTV3Layer3DualGateV180System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
        gate_rank=2,
        gate_hidden_dim=4,
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    local = system.prepare_local_memory(batch, cache)
    local["candidate_is_object"] = batch["real_obj_pad_masks"].clone()
    return system, batch, local


def _forward(system, batch, local, mode):
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode=mode
    )
    return baseline, output


def test_v180_is_one_layer3_to_layer4_read_and_phase_boundaries_are_disjoint():
    system, _, _ = _fixture()
    source = configure_v180_source_training(system)
    assert source["architecture_audit"]["insertion_count_per_forward"] == 1
    assert source["architecture_audit"]["human_insertion_after_layer"] == 3
    assert source["architecture_audit"]["human_insertion_before_layer"] == 4
    assert all(
        not any(fragment in name for fragment in V180_GATE_PARAMETER_FRAGMENTS)
        for name in source["trainable_names"]
    )
    gate = configure_v180_gate_training(system)
    assert gate["trainable_names"]
    assert all(
        any(fragment in name for fragment in V180_GATE_PARAMETER_FRAGMENTS)
        for name in gate["trainable_names"]
    )
    assert all(not parameter.requires_grad for parameter in system.navigation_model.parameters())
    assert all(not parameter.requires_grad for parameter in system.point_encoder.parameters())


def test_v180_off_and_ptv3_zero_are_exact_baseline():
    system, batch, local = _fixture()
    baseline, off = _forward(system, batch, local, "off")
    assert torch.equal(off["ground_logits"], baseline["ground_logits"])
    assert torch.equal(off["decision_logits"], baseline["decision_logits"])
    baseline, zero = _forward(system, batch, zero_ptv3_backbone(local), "public")
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])


def test_v180_public_gate_can_preserve_or_abstain_from_frozen_source():
    system, batch, local = _fixture()
    fusion = system.point_memory_adapter.fusion
    with torch.no_grad():
        fusion.gate_raw.fill_(0.5)
    _, source = _forward(system, batch, local, "source_public")
    _, opened = _forward(system, batch, local, "public")
    assert torch.equal(source["ground_logits"], opened["ground_logits"])
    with torch.no_grad():
        fusion.rescue_up.bias.fill_(-4.0)
        fusion.harm_up.bias.fill_(4.0)
    baseline, closed = _forward(system, batch, local, "public")
    assert torch.equal(closed["ground_logits"], baseline["ground_logits"])
    assert torch.equal(closed["decision_logits"], baseline["decision_logits"])


def test_v180_frozen_source_roundtrip_excludes_gate_parameters():
    system, _, _ = _fixture()
    source = v180_source_state(system)
    assert source
    assert all(
        not any(fragment in name for fragment in V180_GATE_PARAMETER_FRAGMENTS)
        for name in source
    )
    before = {name: value.clone() for name, value in source.items()}
    with torch.no_grad():
        for name, parameter in system.named_parameters():
            if name in source:
                parameter.add_(1.0)
    report = load_frozen_v180_source(system, before)
    assert report["complete"] is True
    restored = v180_source_state(system)
    assert all(torch.equal(before[name], restored[name]) for name in before)
