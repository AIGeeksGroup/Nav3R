from __future__ import annotations

import copy

import torch

from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)


def _memory() -> dict[str, torch.Tensor]:
    torch.manual_seed(140)
    batch, candidates, tokens = 2, 4, 6
    query_locs = torch.randn(batch, candidates, 6)
    offsets = 0.8 * torch.randn(batch, candidates, tokens, 3)
    point_locs = query_locs[..., :3].unsqueeze(-2) + offsets
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    shell = torch.full_like(distance, 2, dtype=torch.long)
    shell[distance < 1.5] = 1
    shell[distance < 0.5] = 0
    point_mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    point_mask[0, 3] = False
    query_valid = torch.ones(batch, candidates, dtype=torch.bool)
    query_valid[0, 3] = False
    return {
        "local_backbone_features": torch.randn(
            batch, candidates, tokens, 12
        ),
        "local_point_locs": point_locs,
        "local_point_distance": distance,
        "local_point_mask": point_mask,
        "local_shell_index": shell,
        "local_semantic_features": torch.randn(
            batch, candidates, tokens, 8
        ),
        "local_semantic_mask": point_mask.clone(),
        "query_locs": query_locs,
        "query_valid": query_valid,
        "candidate_is_object": torch.tensor(
            [[False, True, True, False], [True, False, True, False]]
        ),
    }


def _ranker() -> CandidateLocalPTV3GeometricShellRankerV140:
    torch.manual_seed(141)
    return CandidateLocalPTV3GeometricShellRankerV140(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
        geometry_rank=4,
    )


def test_v140_ptv3_zero_is_exact_zero_for_ground_type_and_context() -> None:
    model = _ranker().eval()
    local = _memory()
    local["local_backbone_features"].zero_()
    output = model(local, torch.tensor([0, 1]), return_attention=True)
    valid = local["query_valid"]
    assert torch.equal(
        output["logits"][valid], torch.zeros_like(output["logits"][valid])
    )
    assert torch.equal(
        output["candidate_type_logits"],
        torch.zeros_like(output["candidate_type_logits"]),
    )
    assert torch.equal(
        output["candidate_context"],
        torch.zeros_like(output["candidate_context"]),
    )
    assert torch.equal(
        output["geometric_candidate_context"],
        torch.zeros_like(output["geometric_candidate_context"]),
    )


def test_v140_coordinate_and_shell_binding_changes_explicit_context() -> None:
    model = _ranker().eval()
    local = _memory()
    baseline = model(local, torch.tensor([2, 3]), return_attention=True)
    changed = copy.deepcopy(local)
    relative = (
        changed["local_point_locs"]
        - changed["query_locs"][..., :3].unsqueeze(-2)
    )
    changed_relative = torch.flip(relative, dims=(1, 2)) * 1.7
    changed["local_point_locs"] = (
        changed["query_locs"][..., :3].unsqueeze(-2) + changed_relative
    )
    changed["local_point_distance"] = torch.linalg.vector_norm(
        changed_relative, dim=-1
    )
    changed_shell = torch.full_like(
        changed["local_shell_index"], 2, dtype=torch.long
    )
    changed_shell[changed["local_point_distance"] < 1.5] = 1
    changed_shell[changed["local_point_distance"] < 0.5] = 0
    changed["local_shell_index"] = changed_shell
    controlled = model(changed, torch.tensor([2, 3]), return_attention=True)
    assert not torch.allclose(
        baseline["geometric_candidate_context"],
        controlled["geometric_candidate_context"],
    )
    valid = local["query_valid"]
    assert not torch.allclose(
        baseline["logits"][valid], controlled["logits"][valid]
    )


def test_v140_audit_declares_forced_ptv3_geometry_interaction() -> None:
    audit = _ranker().audit()
    assert audit["schema"].endswith("/v140")
    assert audit["feature_geometry_outer_product_before_pooling"] is True
    assert audit["separate_attention_and_projection_per_metric_shell"] is True
    assert audit["geometry_or_semantics_can_create_value_without_ptv3"] is False
    assert audit["ptv3_backbone_zero_exact_zero_valid_logits"] is True
    assert audit["goal_coordinates_used"] is False
