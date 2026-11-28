from __future__ import annotations

import copy

import torch

from nav3r.integration.mtu3d_ptv3_geometric_shell_fusion_v159 import (
    GeometricShellQueryFusionV159,
    V159_ADAPTER_SCHEMA,
    embed_frozen_v140_ranker,
    load_embedded_frozen_v140_ranker,
)
from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)


def _ranker() -> CandidateLocalPTV3GeometricShellRankerV140:
    torch.manual_seed(159)
    return CandidateLocalPTV3GeometricShellRankerV140(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
        geometry_rank=4,
    )


def _memory(*, backbone_zero: bool = False) -> dict[str, torch.Tensor | str]:
    torch.manual_seed(160)
    batch, candidates, tokens = 1, 4, 6
    query_locs = torch.randn(batch, candidates, 6)
    offsets = 0.8 * torch.randn(batch, candidates, tokens, 3)
    point_locs = query_locs[..., :3].unsqueeze(-2) + offsets
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    shell = torch.full_like(distance, 2, dtype=torch.long)
    shell[distance < 1.5] = 1
    shell[distance < 0.5] = 0
    point_mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    query_valid = torch.ones(batch, candidates, dtype=torch.bool)
    backbone = torch.randn(batch, candidates, tokens, 12)
    if backbone_zero:
        backbone.zero_()
    return {
        "local_backbone_features": backbone,
        "local_point_locs": point_locs,
        "local_point_distance": distance,
        "local_point_mask": point_mask,
        "local_shell_index": shell,
        "local_semantic_features": torch.randn(
            batch, candidates, tokens, 8
        ),
        "local_semantic_mask": point_mask.clone(),
        "local_confidence": torch.ones(batch, candidates, tokens),
        "local_has_evidence": point_mask.any(dim=-1),
        "query_locs": query_locs,
        "query_valid": query_valid,
        "candidate_is_object": torch.tensor(
            [[False, True, True, False]]
        ),
        "goal_category_index": torch.tensor([2]),
        "gate_mode": "public",
    }


def _fusion() -> GeometricShellQueryFusionV159:
    return GeometricShellQueryFusionV159(
        _ranker(),
        hidden_size=12,
        bridge_rank=4,
        ranker_checkpoint_sha256="frozen-v140-test",
    )


def test_v159_public_initialization_and_off_mode_are_exact_identity() -> None:
    fusion = _fusion()
    query = torch.randn(1, 4, 12)
    memory = _memory()
    assert torch.equal(fusion(2, query, memory), query)
    fusion.combined_gate_raw.data.fill_(1.0)
    fusion.geometry_gate_raw.data.fill_(1.0)
    memory["gate_mode"] = "off"
    assert torch.equal(fusion(2, query, memory), query)


def test_v159_raw_mode_changes_query_but_ptv3_zero_is_exact_identity() -> None:
    fusion = _fusion()
    query = torch.randn(1, 4, 12)
    memory = _memory()
    memory["gate_mode"] = "raw"
    assert not torch.equal(fusion(2, query, memory), query)
    correct_audit = fusion.last_forward_audit()
    assert correct_audit["total_query_delta_max_abs"] > 0
    assert correct_audit["total_query_delta_nonzero_fraction"] > 0
    zero = _memory(backbone_zero=True)
    zero["gate_mode"] = "raw"
    assert torch.equal(fusion(2, query, zero), query)
    zero_audit = fusion.last_forward_audit()
    assert zero_audit["total_query_delta_max_abs"] == 0
    assert zero_audit["total_query_delta_nonzero_fraction"] == 0


def test_v159_coordinate_binding_changes_layer3_query_update() -> None:
    fusion = _fusion()
    query = torch.randn(1, 4, 12)
    memory = _memory()
    memory["gate_mode"] = "raw"
    baseline = fusion(2, query, memory)
    controlled = copy.deepcopy(memory)
    relative = (
        controlled["local_point_locs"]
        - controlled["query_locs"][..., :3].unsqueeze(-2)
    )
    changed_relative = torch.flip(relative, dims=(1, 2)) * 1.7
    controlled["local_point_locs"] = (
        controlled["query_locs"][..., :3].unsqueeze(-2)
        + changed_relative
    )
    controlled["local_point_distance"] = torch.linalg.vector_norm(
        changed_relative, dim=-1
    )
    shell = torch.full_like(controlled["local_shell_index"], 2)
    shell[controlled["local_point_distance"] < 1.5] = 1
    shell[controlled["local_point_distance"] < 0.5] = 0
    controlled["local_shell_index"] = shell
    changed = fusion(2, query, controlled)
    assert not torch.allclose(baseline, changed)


def test_v159_embedded_ranker_round_trip_and_audit() -> None:
    ranker = _ranker().eval()
    payload = embed_frozen_v140_ranker(
        ranker, source_checkpoint_sha256="ranker-sha"
    )
    loaded = load_embedded_frozen_v140_ranker(payload)
    assert loaded.audit() == ranker.audit()
    assert all(not parameter.requires_grad for parameter in loaded.parameters())
    fusion = GeometricShellQueryFusionV159(
        loaded,
        hidden_size=12,
        bridge_rank=4,
        ranker_checkpoint_sha256="ranker-sha",
    )
    report = fusion.audit()
    assert report["schema"] == V159_ADAPTER_SCHEMA
    assert report["candidate_local_geometric_context_used"] is True
    assert report["per_candidate_features_preserved"] is True
    assert report["global_scene_pool_used"] is False
