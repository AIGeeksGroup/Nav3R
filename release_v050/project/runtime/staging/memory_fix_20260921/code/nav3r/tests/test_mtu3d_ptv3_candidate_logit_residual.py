from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_candidate_logit_residual import (
    MTU3DPTV3CandidateLogitResidualSystem,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    candidate_memory_optimizer_groups,
    configure_frozen_candidate_memory_training,
)


class _FakeMTU3D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query_layer = nn.Linear(8, 8)
        self.mv_encoder = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
        self.ground = nn.Linear(8, 1)
        self.decision = nn.Linear(8, 2)
        self.unified_encoder = _FakeUnifiedEncoder()

    def ground_head(self, query, valid):
        return self.ground(query).squeeze(-1).masked_fill(~valid.bool(), float("-inf"))

    def decision_head(self, query, valid):
        valid = valid.bool()
        pooled = (query * valid.unsqueeze(-1)).sum(1) / valid.sum(
            1, keepdim=True
        ).clamp_min(1)
        return self.decision(pooled)

    def forward(self, batch):
        query = self.query_layer(batch["base_query"])
        valid = batch["query_pad_masks"].bool()
        ground = self.ground_head(query, valid)
        output = dict(batch)
        output.update(
            {
                "ground_logits": ground,
                "og3d_logits": ground,
                "decision_logits": self.decision_head(query, valid),
                "mtu3d_query_features": query,
            }
        )
        return output


class _FakeCrossAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(8, 2, batch_first=True)
        self.norm = nn.LayerNorm(8)


class _FakeUnifiedLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory2ca = nn.ModuleDict({"mv": _FakeCrossAttention()})


class _FakeUnifiedEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.unified_encoder = nn.ModuleList(
            [_FakeUnifiedLayer() for _ in range(4)]
        )


class _FakePointEncoder(nn.Module):
    retain_high_resolution_cache = True

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(8, 8)

    def encode_frozen_backbone(self, point_input):
        return point_input


def _fixture():
    torch.manual_seed(73)
    system = MTU3DPTV3CandidateLogitResidualSystem(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
    }
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [
                [0.1, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [0.9, 0.0, 0.0],
                [1.3, 0.0, 0.0],
                [2.6, 0.0, 0.0],
            ]
        ),
        "highres_confidence": torch.tensor([[0.9], [0.8], [0.7], [0.6], [0.5]]),
    }
    return system, batch, cache


def _semantic_fixture():
    system, batch, cache = _fixture()
    semantic_system = MTU3DPTV3CandidateLogitResidualSystem(
        system.point_encoder,
        system.navigation_model,
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        semantic_feature_dim=4,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch.update(
        {
            "ptv3_segment_locs": torch.tensor(
                [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [1.0, 0.0, 0.0, 0.4, 0.4, 0.4]]]
            ),
            "ptv3_segment_semantic_features": torch.randn(1, 2, 4),
            "ptv3_segment_valid": torch.tensor([[True, True]]),
        }
    )
    return semantic_system, batch, cache


def test_v27_zero_gate_is_exact_baseline_and_raw_path_has_signal():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert not torch.equal(output["ptv3_raw_ground_logits"], baseline["ground_logits"])
    audit = output["ptv3_candidate_memory_audit"]
    assert audit["fusion_site"] == "after_frozen_mtu3d_ground_and_decision_heads"
    assert audit["global_point_pool_used"] is False


def test_v27_empty_evidence_is_exact_baseline_even_with_open_gate():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    empty = dict(cache)
    empty["highres_point_locs"] = torch.full_like(
        cache["highres_point_locs"], 100.0
    )
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), empty, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.equal(output["ptv3_raw_ground_logits"], baseline["ground_logits"])
    assert not bool(output["ptv3_local_has_evidence"].any())


def test_v27_uses_distinct_candidate_local_evidence_not_one_scene_vector():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    delta = output["ptv3_direct_ground_delta"][0, :2]
    assert not torch.equal(delta[0], delta[1])
    assert output["ptv3_local_has_evidence"][0, :2].all()


def test_v27_only_direct_adapter_is_trainable_and_receives_gradients():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    assert report["architecture_audit"]["zero_gate_exact_frozen_baseline"] is True
    assert all(not p.requires_grad for p in system.navigation_model.parameters())
    assert all(not p.requires_grad for p in system.point_encoder.parameters())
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
    assert system.point_memory_adapter.ground_head.weight.grad is not None
    assert all(p.grad is None for p in system.navigation_model.parameters())


def test_v27_prebound_and_highres_paths_match():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.35)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    cached = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    prebound = system.forward_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(prebound["ground_logits"], cached["ground_logits"])
    assert torch.equal(prebound["decision_logits"], cached["decision_logits"])
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(public["ground_logits"], cached["ground_logits"])


def test_v28_lifts_same_source_semantics_and_audits_no_label_leakage():
    system, batch, cache = _semantic_fixture()
    local = system.prepare_local_memory(batch, cache)
    assert local["local_semantic_features"].shape[-1] == 4
    assert bool(local["local_semantic_mask"].any())
    audit = system.point_memory_adapter.audit()
    assert audit["architecture"].endswith("_v28")
    assert audit["same_source_rgb_segment_semantics"] is True
    assert audit["semantic_lifting_uses_goal_coordinates"] is False
    assert audit["semantic_lifting_uses_teacher_labels"] is False


def test_v28_zero_gate_remains_exact_baseline_with_semantic_features():
    system, batch, cache = _semantic_fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v29_uses_frozen_official_mtu3d_mv_alignment_before_fusion():
    torch.manual_seed(91)
    navigation = _FakeMTU3D()
    system = MTU3DPTV3CandidateLogitResidualSystem(
        _FakePointEncoder(),
        navigation,
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        semantic_feature_dim=8,
        semantic_features_preencoded_by_mtu3d=True,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        "ptv3_segment_locs": torch.tensor(
            [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [1.0, 0.0, 0.0, 0.4, 0.4, 0.4]]]
        ),
        "ptv3_segment_semantic_features": torch.randn(1, 2, 8),
        "ptv3_segment_valid": torch.tensor([[True, True]]),
    }
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0], [1.3, 0.0, 0.0], [2.6, 0.0, 0.0]]
        ),
    }
    configure_frozen_candidate_memory_training(system)
    raw_local = system.prepare_local_memory(batch, cache)
    aligned = system._align_local_semantics_with_frozen_mtu3d(raw_local)
    assert aligned["local_semantic_feature_source"].startswith(
        "same_source_segment_feature_after_frozen"
    )
    assert not torch.equal(
        aligned["local_semantic_features"], raw_local["local_semantic_features"]
    )
    assert isinstance(system.point_memory_adapter.fusion.semantic_projector, nn.Identity)
    audit = system.point_memory_adapter.audit()
    assert audit["architecture"].endswith("_v29")
    assert audit[
        "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder"
    ] is True
    baseline = navigation(dict(batch))
    output = system.forward_from_point_cache(batch, cache, baseline_output=baseline)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert all(parameter.grad is None for parameter in navigation.parameters())


def test_v30_low_rank_compatibility_is_zero_exact_and_uses_ptv3_tokens():
    torch.manual_seed(103)
    navigation = _FakeMTU3D()
    system = MTU3DPTV3CandidateLogitResidualSystem(
        _FakePointEncoder(),
        navigation,
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        semantic_feature_dim=8,
        semantic_features_preencoded_by_mtu3d=True,
        compatibility_rank=4,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        "ptv3_segment_locs": torch.tensor(
            [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [1.0, 0.0, 0.0, 0.4, 0.4, 0.4]]]
        ),
        "ptv3_segment_semantic_features": torch.randn(1, 2, 8),
        "ptv3_segment_valid": torch.tensor([[True, True]]),
    }
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0], [1.3, 0.0, 0.0], [2.6, 0.0, 0.0]]
        ),
        "highres_confidence": torch.ones(5, 1),
    }
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["architecture"].endswith("_v30")
    assert audit["compatibility_rank"] == 4
    assert audit["shared_query_semantic_lora"] is True
    assert audit["ptv3_low_rank_bilinear_compatibility"] is True
    baseline = navigation(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    zero_gate = system.forward_from_local_memory(
        batch, local, baseline_output=baseline
    )
    assert torch.equal(zero_gate["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero_gate["decision_logits"], baseline["decision_logits"])
    assert not torch.equal(
        zero_gate["ptv3_raw_ground_logits"], baseline["ground_logits"]
    )

    no_backbone = {key: value.clone() if torch.is_tensor(value) else value for key, value in local.items()}
    no_backbone["local_backbone_features"].zero_()
    correct_raw = system.forward_public_from_local_memory(
        batch, local, baseline_output=baseline, gate_mode="raw"
    )
    no_backbone_raw = system.forward_public_from_local_memory(
        batch, no_backbone, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(
        correct_raw["ground_logits"], no_backbone_raw["ground_logits"]
    )

    loss = zero_gate["ground_logits"][0, :2].square().mean()
    loss = loss + zero_gate["ptv3_raw_ground_logits"][0, :2].square().mean()
    loss = loss + zero_gate["ptv3_raw_decision_logits"].square().mean()
    loss.backward()
    adapter = system.point_memory_adapter
    assert adapter.gate_raw.grad is not None
    assert adapter.geometry_point.weight.grad is not None
    assert adapter.semantic_lora_b.weight.grad is not None
    assert all(parameter.grad is None for parameter in navigation.parameters())


def test_v31_low_rank_token_attention_is_zero_exact_and_coordinate_causal():
    torch.manual_seed(131)
    navigation = _FakeMTU3D()
    system = MTU3DPTV3CandidateLogitResidualSystem(
        _FakePointEncoder(),
        navigation,
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        semantic_feature_dim=8,
        semantic_features_preencoded_by_mtu3d=True,
        causal_cross_attention_rank=4,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        "ptv3_segment_locs": torch.tensor(
            [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [1.0, 0.0, 0.0, 0.4, 0.4, 0.4]]]
        ),
        "ptv3_segment_semantic_features": torch.randn(1, 2, 8),
        "ptv3_segment_valid": torch.tensor([[True, True]]),
    }
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.4, 0.1, 0.0], [0.9, 0.0, 0.2], [1.3, 0.0, 0.0], [2.6, 0.0, 0.0]]
        ),
        "highres_confidence": torch.ones(5, 1),
    }
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["architecture"].endswith("_v31")
    assert audit["attention_rank"] == 4
    assert audit["candidate_local_token_attention"] is True
    assert audit["relative_xyz_directly_affects_attention"] is True
    assert audit["attention_value_source"] == "frozen_ptv3_backbone_only"
    assert audit["auxiliary_conditioning_can_generate_value_without_ptv3"] is False
    assert audit["ptv3_backbone_zero_exact_frozen_baseline"] is True
    baseline = navigation(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    zero_gate = system.forward_from_local_memory(batch, local, baseline_output=baseline)
    assert torch.equal(zero_gate["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero_gate["decision_logits"], baseline["decision_logits"])

    changed_coordinates = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    valid = changed_coordinates["local_point_mask"].bool()
    changed_coordinates["local_point_locs"][valid] = torch.roll(
        changed_coordinates["local_point_locs"][valid], shifts=1, dims=0
    )
    correct_raw = system.forward_public_from_local_memory(
        batch, local, baseline_output=baseline, gate_mode="raw"
    )
    shuffled_raw = system.forward_public_from_local_memory(
        batch, changed_coordinates, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(correct_raw["ground_logits"], shuffled_raw["ground_logits"])

    no_ptv3 = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    no_ptv3["local_backbone_features"].zero_()
    no_ptv3_raw = system.forward_public_from_local_memory(
        batch, no_ptv3, baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(no_ptv3_raw["ground_logits"], baseline["ground_logits"])
    assert torch.equal(no_ptv3_raw["decision_logits"], baseline["decision_logits"])

    loss = zero_gate["ground_logits"][0, :2].square().mean()
    loss = loss + zero_gate["ptv3_raw_ground_logits"][0, :2].square().mean()
    loss.backward()
    adapter = system.point_memory_adapter
    assert adapter.gate_raw.grad is not None
    assert adapter.query_projector.weight.grad is not None
    assert adapter.relative_projector.weight.grad is not None
    assert all(parameter.grad is None for parameter in navigation.parameters())


def test_v42_final_query_lora_point_aux_uses_frozen_heads_and_is_ptv3_zero_exact():
    torch.manual_seed(141)
    navigation = _FakeMTU3D()
    system = MTU3DPTV3CandidateLogitResidualSystem(
        _FakePointEncoder(),
        navigation,
        point_feature_dim=8,
        hidden_size=8,
        num_heads=2,
        semantic_feature_dim=8,
        semantic_features_preencoded_by_mtu3d=True,
        final_query_lora_rank=2,
        final_query_point_auxiliary=True,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
        ),
        "ptv3_segment_locs": torch.tensor(
            [[[0.0, 0.0, 0.0, 0.4, 0.4, 0.4], [1.0, 0.0, 0.0, 0.4, 0.4, 0.4]]]
        ),
        "ptv3_segment_semantic_features": torch.randn(1, 2, 8),
        "ptv3_segment_valid": torch.tensor([[True, True]]),
    }
    cache = {
        "highres_backbone_features": torch.randn(5, 8),
        "highres_point_batch": torch.zeros(5, dtype=torch.long),
        "highres_point_locs": torch.tensor(
            [[0.1, 0.0, 0.0], [0.4, 0.1, 0.0], [0.9, 0.0, 0.2], [1.3, 0.0, 0.0], [2.6, 0.0, 0.0]]
        ),
        "highres_confidence": torch.ones(5, 1),
    }
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["architecture"].endswith("_v42")
    assert audit["lora_rank"] == 2
    assert audit["original_mtu3d_heads_consume_updated_query"] is True
    assert audit["point_only_auxiliary_ranker"] is True
    assert audit["attention_value_source"].endswith("bias_free")

    baseline = navigation(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    zero_gate = system.forward_from_local_memory(batch, local, baseline_output=baseline)
    assert torch.equal(zero_gate["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero_gate["decision_logits"], baseline["decision_logits"])
    assert "ptv3_final_query_delta" in zero_gate
    assert "ptv3_aux_ground_logits" in zero_gate
    assert not torch.equal(
        zero_gate["ptv3_raw_ground_logits"], baseline["ground_logits"]
    )

    semantic_zero = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    semantic_zero["local_semantic_features"].zero_()
    semantic_zero_raw = system.forward_public_from_local_memory(
        batch, semantic_zero, baseline_output=baseline, gate_mode="raw"
    )
    correct_raw = system.forward_public_from_local_memory(
        batch, local, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(
        correct_raw["ground_logits"], semantic_zero_raw["ground_logits"]
    )

    changed_coordinates = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    valid_points = changed_coordinates["local_point_mask"].bool()
    changed_coordinates["local_point_locs"][valid_points] = torch.roll(
        changed_coordinates["local_point_locs"][valid_points], shifts=1, dims=0
    )
    coordinate_raw = system.forward_public_from_local_memory(
        batch, changed_coordinates, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(correct_raw["ground_logits"], coordinate_raw["ground_logits"])

    no_ptv3 = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    no_ptv3["local_backbone_features"].zero_()
    no_ptv3_raw = system.forward_public_from_local_memory(
        batch, no_ptv3, baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(no_ptv3_raw["ground_logits"], baseline["ground_logits"])
    assert torch.equal(no_ptv3_raw["decision_logits"], baseline["decision_logits"])

    loss = zero_gate["ground_logits"][0, :2].square().mean()
    loss = loss + zero_gate["ptv3_raw_ground_logits"][0, :2].square().mean()
    loss = loss + zero_gate["ptv3_raw_decision_logits"].square().mean()
    loss.backward()
    adapter = system.point_memory_adapter
    assert adapter.gate_raw.grad is not None
    assert adapter.point_down.weight.grad is not None
    assert adapter.semantic_query.weight.grad is not None
    assert all(parameter.grad is None for parameter in navigation.parameters())
