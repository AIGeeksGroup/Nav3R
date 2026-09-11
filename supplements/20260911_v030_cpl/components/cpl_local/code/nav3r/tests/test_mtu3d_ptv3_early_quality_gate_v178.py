from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_early_quality_gate_v178 import (
    CandidateRelativeEarlyQualityAttentionV178,
    MTU3DPTV3EarlyQualityGroundV178System,
    V178_QUALITY_FEATURE_NAMES,
    load_v171_source_into_v178,
    normalized_reconstruction_quality_features_v178,
)
from nav3r.integration.mtu3d_ptv3_early_token_ground_v171 import (
    MTU3DPTV3EarlyTokenGroundV171System,
)
from nav3r.tests.test_mtu3d_ptv3_early_token_srt_v170 import (
    _FakeMTU3D,
    _FakePointEncoder,
    _fixture,
)


def test_v178_training_report_runtime_imports_math_for_finite_gate_audit() -> None:
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
    )
    tree = ast.parse(script.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.Import)
        and any(alias.name == "math" for alias in node.names)
        for node in tree.body
    )


def source_attention(hidden: int = 8, heads: int = 2) -> nn.Module:
    return SimpleNamespace(
        multihead_attn=nn.MultiheadAttention(hidden, heads, batch_first=True)
    )


def memory(*, gate_mode: str = "public", zero_features: bool = False) -> dict:
    torch.manual_seed(3)
    features = torch.randn(1, 3, 4, 5)
    if zero_features:
        features.zero_()
    return {
        "local_backbone_features": features,
        "local_point_locs": torch.randn(1, 3, 4, 3),
        "local_point_distance": torch.tensor(
            [[[0.2, 0.4, 1.2, 2.3], [0.3, 0.8, 1.6, 2.5], [0.1, 0.7, 1.9, 2.7]]]
        ),
        "local_point_mask": torch.ones(1, 3, 4, dtype=torch.bool),
        "local_shell_index": torch.tensor(
            [[[0, 0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 2]]]
        ),
        "query_locs": torch.randn(1, 3, 3),
        "query_valid": torch.ones(1, 3, dtype=torch.bool),
        "candidate_is_object": torch.tensor([[True, False, False]]),
        "local_confidence": torch.tensor(
            [[[0.9, 0.8, 0.7, 0.6], [0.5, 0.4, 0.3, 0.2], [0.8, 0.7, 0.6, 0.5]]]
        ),
        "local_observation_count": torch.tensor(
            [[[4.0, 3.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0], [3.0, 2.0, 2.0, 1.0]]]
        ),
        "local_age": torch.tensor(
            [[[0.0, 1.0, 2.0, 3.0], [8.0, 7.0, 6.0, 5.0], [1.0, 2.0, 3.0, 4.0]]]
        ),
        "local_semantic_features": torch.randn(1, 3, 4, 6),
        "local_semantic_mask": torch.tensor(
            [[[True, True, True, True], [True, False, False, False], [True, True, False, False]]]
        ),
        "reconstruction_quality_features": torch.tensor(
            [[0.9, 0.8, 0.7, 0.6, 1.0, 0.8]]
        ),
        "gate_mode": gate_mode,
    }


def layer() -> CandidateRelativeEarlyQualityAttentionV178:
    torch.manual_seed(5)
    module = CandidateRelativeEarlyQualityAttentionV178(
        source_attention(),
        point_feature_dim=5,
        semantic_feature_dim=6,
        shell_count=3,
        rank=2,
        alpha=2.0,
        quality_hidden_dim=7,
    )
    # Stand in for a loaded v171 checkpoint whose public layer gate is open.
    with torch.no_grad():
        module.gate_raw.fill_(0.55)
    return module


def test_v178_quality_feature_topology_and_candidate_relative_signal() -> None:
    module = layer()
    features = module.quality_features(memory())
    assert features.shape == (1, 3, len(V178_QUALITY_FEATURE_NAMES))
    assert torch.isfinite(features).all()
    # Candidate confidence and its relative version must retain candidate
    # identity instead of collapsing to one global scene scalar.
    assert features[0, 0, 0] > features[0, 1, 0]
    relative_index = 13
    assert features[0, 0, relative_index] > 0
    assert features[0, 1, relative_index] < 0


def test_v178_open_quality_gate_keeps_source_and_closed_gate_is_exact_query() -> None:
    module = layer().eval()
    query = torch.randn(1, 3, 8)
    raw_memory = memory(gate_mode="raw")
    public_memory = dict(raw_memory, gate_mode="public")
    raw = module(query, raw_memory)
    public = module(query, public_memory)
    assert not torch.equal(raw, query)
    assert not torch.equal(public, query)
    with torch.no_grad():
        module.quality_up.bias.fill_(-4.0)
    closed = module(query, public_memory)
    assert torch.equal(closed, query)
    raw_after_close = module(query, raw_memory)
    torch.testing.assert_close(raw_after_close, raw)


def test_v178_off_no_points_and_ptv3_zero_are_exact_baseline() -> None:
    module = layer().eval()
    query = torch.randn(1, 3, 8)
    assert torch.equal(module(query, memory(gate_mode="off")), query)
    empty = memory()
    empty["local_point_mask"].zero_()
    assert torch.equal(module(query, empty), query)
    zero = memory(zero_features=True)
    assert torch.equal(module(query, zero), query)
    zero_audit = module.last_quality_audit()
    assert zero_audit["active_candidate_count"] == 3
    assert zero_audit["ptv3_content_active_candidate_count"] == 0
    assert zero_audit["quality_probability_mean"] == 0.0
    assert zero_audit["quality_gate_open_fraction"] == 0.0
    assert zero_audit["closed_candidate_count"] == 3


def test_v178_rejects_reconstruction_quality_shape_drift() -> None:
    module = layer()
    bad = memory()
    bad["reconstruction_quality_features"] = torch.ones(1, 5)
    with pytest.raises(ValueError, match="reconstruction quality shape"):
        module.quality_features(bad)


def test_v178_reconstruction_snapshot_normalization_is_causal_and_bounded() -> None:
    snapshot = {
        "acceptance_rate": 0.8,
        "last_attempt": {"metric_depth_error_median_m": 99.0},
        "last_accepted": {
            "metric_depth_error_median_m": 0.04,
            "metric_depth_error_p90_m": 0.08,
            "ptv3_trusted_voxels": 25000,
            "cumulative_points": 42000,
            "scale_match_count": 6000,
        },
    }
    features = normalized_reconstruction_quality_features_v178(snapshot)
    assert features.shape == (6,)
    assert bool(((0 <= features) & (features <= 1)).all())
    assert features[0].item() == pytest.approx(0.8)
    # The rejected/current attempt is deliberately ignored.
    assert features[1].item() > 0.6
    assert torch.equal(
        normalized_reconstruction_quality_features_v178(None), torch.zeros(6)
    )
    raw_memory = memory()
    raw_memory.pop("reconstruction_quality_features")
    raw_memory["reconstruction_quality"] = snapshot
    embedded = layer().quality_features(raw_memory)
    torch.testing.assert_close(embedded[0, 0, -7:-1], features)
    assert embedded[0, 0, -1].item() == 1.0


def test_v178_exactly_loads_and_preserves_v171_source_before_quality_abstention() -> None:
    _, batch, cache = _fixture()
    torch.manual_seed(17801)
    source = MTU3DPTV3EarlyTokenGroundV171System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        semantic_feature_dim=8,
    )
    source_navigation = source.navigation_model.state_dict()
    source_parameters = {
        name: parameter.detach().clone()
        for name, parameter in source.named_parameters()
        if name.startswith("point_memory_adapter.")
    }
    torch.manual_seed(999)
    target_navigation = _FakeMTU3D()
    target_navigation.load_state_dict(source_navigation)
    target = MTU3DPTV3EarlyQualityGroundV178System(
        _FakePointEncoder(),
        target_navigation,
        point_feature_dim=8,
        semantic_feature_dim=8,
        quality_hidden_dim=7,
    )
    report = load_v171_source_into_v178(target, source_parameters)
    assert report["complete"] is True
    assert report["quality_parameter_names_loaded"] == []

    baseline_source = source.navigation_model(dict(batch))
    baseline_target = target.navigation_model(dict(batch))
    torch.testing.assert_close(
        baseline_target["ground_logits"], baseline_source["ground_logits"]
    )
    local_source = source.prepare_local_memory(batch, cache)
    target_batch = dict(batch)
    target_batch["nav3r_reconstruction_quality"] = {
        "acceptance_rate": 0.8,
        "last_accepted": {
            "metric_depth_error_median_m": 0.04,
            "metric_depth_error_p90_m": 0.08,
            "ptv3_trusted_voxels": 25000,
            "cumulative_points": 42000,
            "scale_match_count": 6000,
        },
    }
    local_target = target.prepare_local_memory(target_batch, cache)
    assert local_target["reconstruction_quality"]["acceptance_rate"] == 0.8
    source_public = source.forward_public_from_local_memory(
        dict(batch), local_source, baseline_output=baseline_source
    )
    target_public = target.forward_public_from_local_memory(
        dict(target_batch), local_target, baseline_output=baseline_target
    )
    torch.testing.assert_close(
        target_public["ground_logits"], source_public["ground_logits"]
    )
    assert torch.equal(
        target_public["decision_logits"], baseline_target["decision_logits"]
    )

    with torch.no_grad():
        for early_layer in target.point_memory_adapter.layers.values():
            early_layer.quality_up.bias.fill_(-4.0)
    closed = target.forward_public_from_local_memory(
        dict(target_batch), local_target, baseline_output=baseline_target
    )
    assert torch.equal(closed["ground_logits"], baseline_target["ground_logits"])
    assert torch.equal(
        closed["decision_logits"], baseline_target["decision_logits"]
    )
