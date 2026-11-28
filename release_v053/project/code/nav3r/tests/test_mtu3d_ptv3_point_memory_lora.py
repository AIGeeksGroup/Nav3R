from __future__ import annotations

import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_point_memory_lora import (
    MTU3DPTV3PointMemoryLoRASystem,
    configure_frozen_point_memory_lora_training,
    point_memory_lora_optimizer_groups,
)


class _SourceCrossAttention(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            hidden_size, 2, batch_first=True, add_zero_attn=True
        )
        self.norm = nn.LayerNorm(hidden_size)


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
        self.backbone = nn.Linear(8, 8)
        self.projector = nn.Linear(8, 8)
        self.confidence_projector = nn.Linear(1, 8)
        self.agent_coord_projector = nn.Linear(3, 8)
        self.fusion_gate_logit = nn.Parameter(torch.tensor(-2.0))

    def project_backbone_cache(self, cache):
        tokens = self.projector(cache["pooled_backbone_features"])
        mask = cache["point_token_mask"]
        return {
            "point_tokens": tokens * mask.unsqueeze(-1),
            "point_token_mask": mask,
            "point_token_locs": cache["point_token_locs"],
            "encoded_point_count": torch.tensor([int(mask.sum())]),
            "hierarchy_levels_restored": 0,
            "backbone_feature_dim": 8,
        }


def _fixture():
    torch.manual_seed(13)
    system = MTU3DPTV3PointMemoryLoRASystem(
        _FakePointEncoder(), _FakeMTU3D(), rank=2, alpha=2.0
    )
    batch = {
        "base_query": torch.randn(1, 3, 8),
        "query_pad_masks": torch.ones(1, 3, dtype=torch.bool),
        "ptv3_query_locs": torch.tensor(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]]
        ),
    }
    cache = {
        "pooled_backbone_features": torch.randn(1, 4, 8),
        "point_token_mask": torch.ones(1, 4, dtype=torch.bool),
        "point_token_locs": torch.tensor(
            [[[0.1, 0.0, 0.0], [0.9, 0.0, 0.0], [2.8, 0.0, 0.0], [5.0, 0.0, 0.0]]]
        ),
    }
    return system, batch, cache


def test_public_step_zero_is_exact_baseline_and_raw_branch_has_signal():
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
    assert output["ptv3_point_memory_append_enabled"] is False
    assert output["ptv3_independent_point_memory_enabled"] is True


def test_empty_point_memory_is_exact_baseline_even_with_open_gates():
    system, batch, cache = _fixture()
    with torch.no_grad():
        for layer in system.point_memory_adapter.layers.values():
            layer.gate_raw.fill_(0.75)
    cache["point_token_mask"].zero_()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.equal(output["ptv3_raw_ground_logits"], baseline["ground_logits"])


def test_only_projection_lora_position_and_gates_are_trainable():
    system, batch, cache = _fixture()
    report = configure_frozen_point_memory_lora_training(system)
    assert report["architecture_audit"]["lora_rank"] == 2
    assert report["architecture_audit"]["point_tokens_appended_to_mv"] is False
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )
    assert all(
        not parameter.requires_grad for parameter in system.point_encoder.backbone.parameters()
    )
    assert system.point_encoder.projector.weight.requires_grad
    assert all(
        layer.lora_q_a.requires_grad and layer.gate_raw.requires_grad
        for layer in system.point_memory_adapter.layers.values()
    )
    groups = point_memory_lora_optimizer_groups(system)
    assert [group["name"] for group in groups] == [
        "point_memory_lora",
        "zero_exact_layer_gates",
    ]

    baseline = system.navigation_model(dict(batch))
    output = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )
    loss = output["ground_logits"].square().mean()
    loss = loss + output["ptv3_raw_ground_logits"].square().mean()
    loss.backward()
    assert all(
        layer.gate_raw.grad is not None
        for layer in system.point_memory_adapter.layers.values()
    )
    assert all(
        parameter.grad is None for parameter in system.navigation_model.parameters()
    )


def test_shuffled_point_positions_change_raw_point_conditioned_result():
    system, batch, cache = _fixture()
    baseline = system.navigation_model(dict(batch))
    original = system.forward_from_point_cache(
        dict(batch), cache, baseline_output=baseline
    )["ptv3_raw_ground_logits"]
    shuffled = dict(cache)
    shuffled["point_token_locs"] = cache["point_token_locs"].flip(1)
    changed = system.forward_from_point_cache(
        dict(batch), shuffled, baseline_output=baseline
    )["ptv3_raw_ground_logits"]
    assert not torch.allclose(original, changed)
