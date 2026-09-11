from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DPTV3CandidateMemoryV77System,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v80 import (
    MTU3DPTV3CandidateMemoryV80System,
    configure_frozen_v80_training,
    load_frozen_v77_base,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _systems():
    old, batch, cache = _v76_fixture()
    kwargs = {
        "point_feature_dim": 8,
        "semantic_feature_dim": 8,
        "shells": ((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        "attention_rank": 4,
        "lora_rank": 2,
    }
    v77 = MTU3DPTV3CandidateMemoryV77System(
        old.point_encoder, old.navigation_model, **kwargs
    )
    v80 = MTU3DPTV3CandidateMemoryV80System(
        old.point_encoder, old.navigation_model, **kwargs
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    return v77, v80, batch, cache


def _adapter_state(system):
    return {
        name: parameter.detach().clone()
        for name, parameter in system.named_parameters()
        if name.startswith("point_memory_adapter.")
    }


def test_v80_zero_gain_exactly_reproduces_loaded_v77_and_only_gain_trains():
    v77, v80, batch, cache = _systems()
    load = load_frozen_v77_base(v80, _adapter_state(v77))
    assert load["semantic_channel_gain_zero_initialized"] is True
    report = configure_frozen_v80_training(v80)
    assert report["trainable_parameter_count"] == 8
    local77 = v77.prepare_local_memory(batch, cache)
    local80 = v80.prepare_local_memory(batch, cache)
    out77 = v77.forward_public_from_local_memory(
        dict(batch), local77, gate_mode="raw"
    )
    out80 = v80.forward_public_from_local_memory(
        dict(batch), local80, gate_mode="raw"
    )
    assert torch.equal(out77["ground_logits"], out80["ground_logits"])
    assert torch.equal(out77["decision_logits"], out80["decision_logits"])


def test_v80_ptv3_zero_is_exact_frozen_baseline_after_nonzero_gain():
    v77, v80, batch, cache = _systems()
    load_frozen_v77_base(v80, _adapter_state(v77))
    with torch.no_grad():
        v80.point_memory_adapter.fusion.semantic_channel_gain_raw.fill_(0.7)
    local = v80.prepare_local_memory(batch, cache)
    baseline = v80.navigation_model(dict(batch))
    output = v80.forward_public_from_local_memory(
        dict(batch), zero_ptv3_backbone(local), baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])

