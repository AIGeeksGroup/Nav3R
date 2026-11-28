from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    candidate_memory_optimizer_groups,
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_early_token_srt_v170 import (
    MTU3DPTV3EarlyTokenSRTV170System,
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
        self.num_blocks = 1


class _FakeMTU3D(nn.Module):
    """Small forward with the same pre-spatial hook contract as Query3DVLE."""

    def __init__(self) -> None:
        super().__init__()
        self.unified_encoder = _Unified()
        self.mv_encoder = nn.Linear(6, 8)
        self.spatial = nn.ModuleList(
            nn.Linear(8, 8, bias=False) for _ in range(4)
        )
        for layer in self.spatial:
            with torch.no_grad():
                layer.weight.copy_(torch.eye(8))
        self.ground = nn.Linear(8, 1)
        self.decision = nn.Linear(8, 2)

    def forward(self, batch):
        query = batch["base_query"]
        adapter = batch.get("nav3r_point_memory_adapter")
        memory = batch.get("nav3r_point_memory")
        for index, spatial in enumerate(self.spatial):
            # Stand-in for frozen mv/vocab+prompt cross-attention.
            query = query + float(index + 1) * 0.01
            if adapter is not None:
                query = adapter.inject_before_spatial(index, query, memory)
            # Stand-in for the frozen spatial self-attention/FFN.
            query = spatial(query)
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
    torch.manual_seed(17001)
    system = MTU3DPTV3EarlyTokenSRTV170System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 24), (0.5, 1.5, 24), (1.5, 3.0, 16)),
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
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
        "highres_confidence": torch.tensor(
            [[0.9], [0.8], [0.7], [0.6], [0.5]]
        ),
        "highres_observation_count": torch.tensor(
            [[5.0], [4.0], [3.0], [2.0], [1.0]]
        ),
        "highres_age": torch.tensor([[0.0], [1.0], [2.0], [3.0], [4.0]]),
    }
    return system, batch, cache


def test_v170_zero_gates_are_bit_exact_baseline_and_raw_path_changes_query():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert not torch.equal(
        output["ptv3_raw_ground_logits"], baseline["ground_logits"]
    )
    assert output["ptv3_early_srt_enabled"] is True
    assert output["ptv3_post_logit_residual_enabled"] is False


def test_v170_reads_candidate_owned_tokens_in_layers_1_2_3_only():
    system, batch, cache = _fixture()
    memory = system._align_local_semantics(
        system._point_memory(batch, cache, gate_mode="raw")
    )
    query = batch["base_query"]
    for index in (0, 1, 2):
        changed = system.point_memory_adapter.inject_before_spatial(
            index, query, memory
        )
        assert not torch.equal(changed, query)
    assert torch.equal(
        system.point_memory_adapter.inject_before_spatial(3, query, memory),
        query,
    )
    audit = system.point_memory_adapter.audit()
    assert audit["zero_based_injection_layers"] == [0, 1, 2]
    assert audit["frozen_digest_layer"] == 4
    assert audit["tokens_per_candidate"] == 64
    assert audit["post_logit_residual_used"] is False


def test_v170_candidate_ownership_prevents_direct_cross_candidate_reads():
    system, batch, cache = _fixture()
    memory = system._align_local_semantics(
        system._point_memory(batch, cache, gate_mode="raw")
    )
    query = batch["base_query"]
    first = system.point_memory_adapter.inject_before_spatial(0, query, memory)
    changed = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in memory.items()
    }
    changed["local_backbone_features"][:, 0].mul_(11.0)
    second = system.point_memory_adapter.inject_before_spatial(0, query, changed)
    assert not torch.equal(first[:, 0], second[:, 0])
    assert torch.equal(first[:, 1], second[:, 1])


def test_v170_ptv3_zero_is_exact_baseline_even_with_open_gates_and_semantics():
    system, batch, cache = _fixture()
    with torch.no_grad():
        for layer in system.point_memory_adapter.layers.values():
            layer.gate_raw.fill_(0.7)
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    assert bool(local["local_semantic_mask"].any())
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v170_cached_local_memory_recovers_candidate_types_from_mtu3d_batch():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    local.pop("candidate_is_object", None)
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    assert output["ptv3_early_srt_enabled"] is True
    layer_audits = system.point_memory_adapter.audit()["last_forward"]
    assert layer_audits["0"]["active_candidate_count"] > 0
    assert layer_audits["0"]["max_abs_delta"] > 0.0


def test_v170_rejects_cached_candidate_type_drift():
    system, batch, cache = _fixture()
    local = system.prepare_local_memory(batch, cache)
    local["candidate_is_object"] = ~batch["real_obj_pad_masks"]
    baseline = system.navigation_model(dict(batch))
    try:
        system.forward_public_from_local_memory(
            dict(batch), local, baseline_output=baseline, gate_mode="raw"
        )
    except RuntimeError as error:
        assert "candidate types disagree" in str(error)
    else:
        raise AssertionError("v170 accepted drifting cached candidate types")


def test_v170_freezes_mtu3d_and_ptv3_while_lora_and_gates_receive_gradients():
    system, batch, cache = _fixture()
    report = configure_frozen_candidate_memory_training(system)
    assert report["architecture_audit"]["injection_stage"].startswith(
        "after_prompt_cross_attention"
    )
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in system.point_encoder.parameters()
    )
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
    layer = system.point_memory_adapter.layers["0"]
    assert layer.gate_raw.grad is not None
    assert layer.lora_q_up.grad is not None
    assert layer.point_projector.weight.grad is not None
    assert all(
        parameter.grad is None
        for parameter in system.navigation_model.parameters()
    )
