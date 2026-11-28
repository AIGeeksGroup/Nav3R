from __future__ import annotations

import copy

import torch

from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    MTU3DPTV3PretrainedRankerFusionV44System,
    PretrainedPTV3RankerQueryFusionV44,
    configure_frozen_v44_training,
    embed_frozen_v43_ranker,
    load_embedded_frozen_v43_ranker,
)
from nav3r.integration.ptv3_candidate_token_ranker_v43 import (
    CandidateLocalPTV3TokenRankerV43,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory import (
    _FakeMTU3D,
    _FakePointEncoder,
)


def memory() -> dict[str, torch.Tensor | str]:
    torch.manual_seed(19)
    batch, candidates, tokens = 1, 3, 5
    query_locs = torch.randn(batch, candidates, 6)
    point_locs = query_locs[..., :3].unsqueeze(-2) + 0.2 * torch.randn(
        batch, candidates, tokens, 3
    )
    mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    return {
        "local_backbone_features": torch.randn(batch, candidates, tokens, 12),
        "local_point_locs": point_locs,
        "local_point_distance": torch.linalg.vector_norm(
            point_locs - query_locs[..., :3].unsqueeze(-2), dim=-1
        ),
        "local_point_mask": mask,
        "local_shell_index": torch.randint(0, 3, (batch, candidates, tokens)),
        "local_semantic_features": torch.randn(batch, candidates, tokens, 8),
        "local_semantic_mask": mask.clone(),
        "local_confidence": torch.rand(batch, candidates, tokens, 1),
        "query_locs": query_locs,
        "query_valid": torch.ones(batch, candidates, dtype=torch.bool),
        "goal_category_index": torch.tensor([1]),
        "gate_mode": "public",
    }


def fusion() -> PretrainedPTV3RankerQueryFusionV44:
    torch.manual_seed(23)
    ranker = CandidateLocalPTV3TokenRankerV43(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
    )
    return PretrainedPTV3RankerQueryFusionV44(
        ranker,
        hidden_size=16,
        bridge_rank=4,
        ranker_checkpoint_sha256="a" * 64,
    )


def test_v44_zero_gate_is_exact_query_and_ranker_is_frozen() -> None:
    model = fusion()
    query = torch.randn(1, 3, 16)
    output = model(2, query, memory())
    assert torch.equal(output, query)
    assert all(not value.requires_grad for value in model.ranker.parameters())


def test_v44_raw_mode_changes_query_and_has_bridge_gradients() -> None:
    model = fusion()
    local = memory()
    local["gate_mode"] = "raw"
    query = torch.randn(1, 3, 16)
    output = model(2, query, local)
    assert not torch.allclose(output, query)
    output.square().mean().backward()
    assert model.bridge_down.weight.grad is not None
    assert model.bridge_up.weight.grad is not None
    assert all(value.grad is None for value in model.ranker.parameters())


def test_v44_ptv3_zero_or_empty_points_are_exact_baseline_with_open_gate() -> None:
    model = fusion()
    model.gate_raw.data.fill_(1.0)
    query = torch.randn(1, 3, 16)
    zero = memory()
    zero["local_backbone_features"].zero_()
    assert torch.equal(model(2, query, zero), query)
    empty = copy.deepcopy(memory())
    empty["local_point_mask"].zero_()
    empty["local_semantic_mask"].zero_()
    assert torch.equal(model(2, query, empty), query)


def test_v44_only_runs_at_predeclared_layer() -> None:
    model = fusion()
    model.gate_raw.data.fill_(1.0)
    query = torch.randn(1, 3, 16)
    assert torch.equal(model(1, query, memory()), query)
    assert torch.equal(model(3, query, memory()), query)


def test_v44_embedded_ranker_roundtrip_is_exact_and_frozen() -> None:
    original = fusion().ranker
    payload = embed_frozen_v43_ranker(
        original, source_checkpoint_sha256="b" * 64
    )
    restored = load_embedded_frozen_v43_ranker(payload)
    assert payload["source_checkpoint_sha256"] == "b" * 64
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    for name, value in original.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])


def test_v44_embedded_ranker_rejects_tensor_corruption() -> None:
    payload = embed_frozen_v43_ranker(
        fusion().ranker, source_checkpoint_sha256="c" * 64
    )
    corrupt = copy.deepcopy(payload)
    first = next(iter(corrupt["state_dict"].values()))
    first.reshape(-1)[0].add_(1.0)
    try:
        load_embedded_frozen_v43_ranker(corrupt)
    except ValueError as error:
        assert "tensor hash mismatch" in str(error)
    else:
        raise AssertionError("corrupt embedded point ranker must fail closed")


def test_v44_system_hook_reaches_frozen_mtu3d_and_only_bridge_trains() -> None:
    ranker = fusion().ranker
    system = MTU3DPTV3PretrainedRankerFusionV44System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        ranker=ranker,
        ranker_checkpoint_sha256="d" * 64,
        point_feature_dim=12,
        semantic_feature_dim=8,
    )
    report = configure_frozen_v44_training(system)
    assert report["architecture_audit"]["human_insertion_after_layer"] == 3
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )
    assert all(not parameter.requires_grad for parameter in ranker.parameters())

    local = memory()
    mask = local["local_point_mask"].bool()
    shell = local["local_shell_index"].long()
    local["local_has_evidence"] = mask.any(dim=-1)
    local["local_shell_counts"] = torch.stack(
        [((shell == index) & mask).sum(dim=-1) for index in range(3)], dim=-1
    )
    batch = {"base_query": torch.randn(1, 3, 8)}
    baseline = system.navigation_model(dict(batch))
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(public["ground_logits"], baseline["ground_logits"])
    raw = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    assert not torch.equal(raw["ground_logits"], baseline["ground_logits"])
    raw["ground_logits"].square().mean().backward()
    assert system.point_memory_adapter.bridge_up.weight.grad is not None
    assert all(
        parameter.grad is None
        for parameter in system.navigation_model.parameters()
    )
