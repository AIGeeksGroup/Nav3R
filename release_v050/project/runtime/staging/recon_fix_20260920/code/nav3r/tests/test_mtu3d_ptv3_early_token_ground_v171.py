from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_early_token_ground_v171 import (
    MTU3DPTV3EarlyTokenGroundV171System,
    V171_ADAPTER_SCHEMA,
)
from nav3r.tests.test_mtu3d_ptv3_early_token_srt_v170 import (
    _FakeMTU3D,
    _FakePointEncoder,
    _fixture,
)


def _v171_fixture():
    _, batch, cache = _fixture()
    torch.manual_seed(17101)
    system = MTU3DPTV3EarlyTokenGroundV171System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        semantic_feature_dim=8,
    )
    return system, batch, cache


def test_v171_raw_early_tokens_change_ground_but_never_decision():
    system, batch, cache = _v171_fixture()
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["ptv3_decision_logits_exact_baseline"] is True
    assert output["ptv3_point_branch_scope"] == "ground_candidate_ranking_only"


def test_v171_public_gate_zero_and_ptv3_zero_are_exact_full_baseline():
    system, batch, cache = _v171_fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    with torch.no_grad():
        for layer in system.point_memory_adapter.layers.values():
            layer.gate_raw.fill_(0.5)
    local = system.prepare_local_memory(batch, cache)
    local["local_backbone_features"].zero_()
    zero = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])


def test_v171_audit_and_freezing_are_explicit():
    system, _, _ = _v171_fixture()
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["schema"] == V171_ADAPTER_SCHEMA
    assert audit["decision_logits_exact_baseline"] is True
    assert audit["point_branch_scope"] == "ground_candidate_ranking_only"
    assert audit["zero_based_injection_layers"] == [0, 1, 2]
    assert all(not p.requires_grad for p in system.navigation_model.parameters())
    assert all(not p.requires_grad for p in system.point_encoder.parameters())


def test_v171_rejects_missing_same_forward_baseline():
    system, batch, cache = _v171_fixture()
    local = system.prepare_local_memory(batch, cache)
    try:
        system.forward_public_from_local_memory(dict(batch), local)
    except RuntimeError as error:
        assert "same-forward frozen baseline decision" in str(error)
    else:
        raise AssertionError("v171 accepted a missing same-forward baseline")
