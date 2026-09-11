from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    MTU3DPTV3CandidateMemorySystem,
    candidate_memory_optimizer_groups,
    configure_frozen_candidate_memory_training,
)


class _SourceCrossAttention(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            hidden_size, 2, batch_first=True
        )


class _SourceLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mv = _SourceCrossAttention()
        self.memory2ca = {"mv": self.mv}


class _Unified(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.unified_encoder = nn.ModuleList([_SourceLayer() for _ in range(4)])


class _FakeMTU3D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.unified_encoder = _Unified()
        self.ground = nn.Linear(8, 1)
        self.decision = nn.Linear(8, 2)

    def forward(self, batch):
        query = batch["base_query"]
        adapter = batch.get("nav3r_point_memory_adapter")
        point_memory = batch.get("nav3r_point_memory")
        for index in range(4):
            if adapter is not None:
                query = adapter(index, query, point_memory)
        ground = self.ground(query).squeeze(-1)
        decision = self.decision(query.mean(dim=1))
        output = dict(batch)
        output.update(
            {
                "ground_logits": ground,
                "og3d_logits": ground,
                "decision_logits": decision,
                "mtu3d_query_features": query,
            }
        )
        return output


class _FakePointEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.retain_high_resolution_cache = True
        self.backbone = nn.Linear(8, 8)

    def encode_frozen_backbone(self, point_input):
        return point_input


def _fixture():
    torch.manual_seed(31)
    system = MTU3DPTV3CandidateMemorySystem(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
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


def test_zero_gate_is_exact_baseline_and_raw_path_has_signal():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert not torch.equal(output["ptv3_raw_ground_logits"], baseline["ground_logits"])
    assert output["ptv3_global_pool_used_for_fusion"] is False
    assert output["ptv3_candidate_memory_audit"][
        "insertion_after_zero_based_layer"
    ] == 2


def test_no_local_evidence_is_exact_baseline_even_with_open_gate():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.8)
    cache = dict(cache)
    cache["highres_point_locs"] = torch.full_like(
        cache["highres_point_locs"], 100.0
    )
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.equal(output["ptv3_raw_ground_logits"], baseline["ground_logits"])
    assert not bool(output["ptv3_local_has_evidence"].any())


def test_adapter_changes_only_the_declared_single_layer():
    system, batch, cache = _fixture()
    memory = system._point_memory(batch, cache, gate_mode="raw")
    query = batch["base_query"]
    assert torch.equal(system.point_memory_adapter(0, query, memory), query)
    assert torch.equal(system.point_memory_adapter(1, query, memory), query)
    assert not torch.equal(system.point_memory_adapter(2, query, memory), query)
    assert torch.equal(system.point_memory_adapter(3, query, memory), query)


def test_goal_conditioning_changes_raw_candidate_memory_result():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    first = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )["ptv3_raw_ground_logits"]
    changed_batch = dict(batch)
    changed_batch["mtu3d_goal_tokens"] = batch["mtu3d_goal_tokens"] + 3.0
    second = system.forward_from_point_cache(
        changed_batch, cache, baseline_output=baseline
    )["ptv3_raw_ground_logits"]
    assert not torch.allclose(first, second)


def test_only_candidate_adapter_is_trainable_and_receives_gradients():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    assert report["architecture_audit"]["global_point_pool_used"] is False
    assert all(not p.requires_grad for p in system.navigation_model.parameters())
    assert all(not p.requires_grad for p in system.point_encoder.parameters())
    assert system.point_memory_adapter.fusion.point_projector.weight.requires_grad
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
    assert system.point_memory_adapter.fusion.point_projector.weight.grad is not None
    assert all(p.grad is None for p in system.navigation_model.parameters())


def test_candidate_local_features_are_not_reduced_to_one_scene_vector():
    system, batch, cache = _fixture()
    memory = system._point_memory(batch, cache, gate_mode="raw")
    assert memory["local_backbone_features"].ndim == 4
    assert memory["local_backbone_features"].shape[:2] == (1, 3)
    assert memory["local_backbone_features"].shape[2] == 6
    # The two real candidates bind different ordered local evidence.
    assert not torch.equal(
        memory["local_backbone_features"][0, 0],
        memory["local_backbone_features"][0, 1],
    )


def test_public_only_forward_matches_regular_public_branch():
    system, batch, cache = _fixture()
    with torch.no_grad():
        system.point_memory_adapter.fusion.gate_raw.fill_(0.35)
    baseline = system.navigation_model(dict(batch))
    regular = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    public_only = system.forward_public_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(public_only["ground_logits"], regular["ground_logits"])
    assert torch.equal(public_only["decision_logits"], regular["decision_logits"])
    assert torch.equal(
        public_only["ptv3_local_has_evidence"],
        regular["ptv3_local_has_evidence"],
    )
    assert public_only["ptv3_gate_mode"] == "public"


def test_prebound_decision_memory_matches_highres_cache_paths():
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
    assert torch.equal(
        prebound["ptv3_raw_ground_logits"], cached["ptv3_raw_ground_logits"]
    )
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(public["ground_logits"], cached["ground_logits"])
    assert torch.equal(public["ptv3_local_has_evidence"], local["local_has_evidence"])
