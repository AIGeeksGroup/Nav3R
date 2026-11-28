from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory_v100 import (
    MTU3DPTV3CandidateMemoryV100System,
    configure_frozen_v100_gate_training,
    load_frozen_v99_scorer,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v99 import fixture


def _v100_fixture():
    source, batch, cache = fixture()
    target = MTU3DPTV3CandidateMemoryV100System(
        source.point_encoder,
        source.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    return source, target, batch, cache


def test_v100_loads_only_scorer_and_resets_both_public_gates() -> None:
    source, target, _, _ = _v100_fixture()
    with torch.no_grad():
        source.point_memory_adapter.fusion.point_key.weight.fill_(0.125)
        source.point_memory_adapter.object_logit_gate_raw.fill_(0.7)
        source.point_memory_adapter.frontier_logit_gate_raw.fill_(-0.4)
    source_state = {
        name: value.detach().clone()
        for name, value in source.named_parameters()
        if name.startswith("point_memory_adapter.")
    }
    report = load_frozen_v99_scorer(target, source_state)
    assert report["source_public_gates_discarded_and_reset_zero"] is True
    assert torch.equal(
        target.point_memory_adapter.fusion.point_key.weight,
        source.point_memory_adapter.fusion.point_key.weight,
    )
    assert target.point_memory_adapter.object_logit_gate_raw.item() == 0.0
    assert target.point_memory_adapter.frontier_logit_gate_raw.item() == 0.0


def test_v100_trains_exactly_two_gates_and_starts_at_frozen_baseline() -> None:
    source, target, batch, cache = _v100_fixture()
    source_state = {
        name: value.detach().clone()
        for name, value in source.named_parameters()
        if name.startswith("point_memory_adapter.")
    }
    load_frozen_v99_scorer(target, source_state)
    report = configure_frozen_v100_gate_training(target)
    assert sorted(report["trainable_names"]) == [
        "point_memory_adapter.frontier_logit_gate_raw",
        "point_memory_adapter.object_logit_gate_raw",
    ]
    local = target.prepare_local_memory(batch, cache)
    baseline = target.navigation_model(dict(batch))
    output = target.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
