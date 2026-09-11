from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from nav3r.integration.ptv3_candidate_token_ranker_v43 import (
    CandidateLocalPTV3TokenRankerV43,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import state_dict_sha256


def memory() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    batch, candidates, tokens = 2, 4, 5
    point_mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    point_mask[0, 3] = False
    query_valid = torch.ones(batch, candidates, dtype=torch.bool)
    query_valid[0, 3] = False
    query_locs = torch.randn(batch, candidates, 6)
    point_locs = query_locs[..., :3].unsqueeze(-2) + 0.3 * torch.randn(
        batch, candidates, tokens, 3
    )
    distance = torch.linalg.vector_norm(
        point_locs - query_locs[..., :3].unsqueeze(-2), dim=-1
    )
    return {
        "local_backbone_features": torch.randn(
            batch, candidates, tokens, 12
        ),
        "local_point_locs": point_locs,
        "local_point_distance": distance,
        "local_point_mask": point_mask,
        "local_shell_index": torch.randint(0, 3, (batch, candidates, tokens)),
        "local_semantic_features": torch.randn(
            batch, candidates, tokens, 8
        ),
        "local_semantic_mask": point_mask.clone(),
        "local_confidence": torch.rand(batch, candidates, tokens, 1),
        "query_locs": query_locs,
        "query_valid": query_valid,
    }


def ranker() -> CandidateLocalPTV3TokenRankerV43:
    torch.manual_seed(11)
    return CandidateLocalPTV3TokenRankerV43(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
    )


def test_v43_shapes_masks_and_gradients() -> None:
    model = ranker()
    local = memory()
    category = torch.tensor([0, 1])
    output = model(local, category, return_attention=True)
    assert output["logits"].shape == (2, 4)
    assert torch.isneginf(output["logits"][0, 3])
    assert output["attention"].shape == (2, 4, 5, 2)
    assert output["candidate_context"].shape == (2, 4, 8)
    loss = F.cross_entropy(output["logits"], torch.tensor([1, 2]))
    loss.backward()
    assert model.category_query.weight.grad is not None
    assert model.point_value.weight.grad is not None


def test_v43_ptv3_zero_is_exact_zero_despite_auxiliary_inputs() -> None:
    model = ranker().eval()
    local = memory()
    local["local_backbone_features"].zero_()
    output = model(local, torch.tensor([2, 3]), return_attention=True)
    logits = output["logits"]
    valid = local["query_valid"]
    assert torch.equal(logits[valid], torch.zeros_like(logits[valid]))
    assert torch.isneginf(logits[~valid]).all()
    assert torch.equal(
        output["candidate_context"],
        torch.zeros_like(output["candidate_context"]),
    )


def test_v43_semantics_and_coordinates_affect_nonzero_ptv3_scores() -> None:
    model = ranker().eval()
    local = memory()
    baseline = model(local, torch.tensor([4, 5]))
    semantic = copy.deepcopy(local)
    semantic["local_semantic_features"] = torch.roll(
        semantic["local_semantic_features"], shifts=1, dims=2
    )
    coordinates = copy.deepcopy(local)
    relative = (
        coordinates["local_point_locs"]
        - coordinates["query_locs"][..., :3].unsqueeze(-2)
    )
    coordinates["local_point_locs"] = (
        coordinates["query_locs"][..., :3].unsqueeze(-2)
        + torch.roll(relative, shifts=1, dims=2)
    )
    coordinates["local_point_distance"] = torch.linalg.vector_norm(
        coordinates["local_point_locs"]
        - coordinates["query_locs"][..., :3].unsqueeze(-2),
        dim=-1,
    )
    assert not torch.allclose(
        baseline[local["query_valid"]],
        model(semantic, torch.tensor([4, 5]))[local["query_valid"]],
    )
    assert not torch.allclose(
        baseline[local["query_valid"]],
        model(coordinates, torch.tensor([4, 5]))[local["query_valid"]],
    )


def test_v43_keeps_ptv3_tokens_without_semantic_coverage() -> None:
    model = ranker().eval()
    local = memory()
    local["local_semantic_mask"].zero_()
    first = model(local, torch.tensor([0, 1]), return_attention=True)
    expected_active = (
        local["local_point_mask"] & local["query_valid"].unsqueeze(-1)
    ).any(dim=-1)
    assert first["active"].equal(expected_active)
    assert bool(first["candidate_context"].abs().sum() > 0)

    # Masked semantic payload bytes cannot influence the PTv3-only path.
    changed = copy.deepcopy(local)
    changed["local_semantic_features"].normal_(mean=100.0, std=20.0)
    second = model(changed, torch.tensor([0, 1]), return_attention=True)
    valid = local["query_valid"]
    assert torch.equal(first["logits"][valid], second["logits"][valid])


def test_v43_audit_declares_identifiable_value_path() -> None:
    audit = ranker().audit()
    assert audit["global_scene_pool_used"] is False
    assert audit["all_local_ptv3_tokens_available_to_attention"] is True
    assert audit["ptv3_token_validity_independent_of_semantic_coverage"] is True
    assert audit["score_value_source"].startswith("frozen_ptv3_backbone_only")
    assert audit["ptv3_backbone_zero_exact_zero_valid_logits"] is True


def test_v43_state_hash_supports_scalar_parameters() -> None:
    first = state_dict_sha256(ranker().state_dict())
    second = state_dict_sha256(ranker().state_dict())
    assert len(first) == 64
    assert first == second
