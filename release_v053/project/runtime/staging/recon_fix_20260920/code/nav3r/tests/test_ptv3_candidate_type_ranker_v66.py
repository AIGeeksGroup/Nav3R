import torch

from nav3r.integration.ptv3_candidate_type_ranker_v66 import (
    CandidateLocalPTV3TypeRankerV66,
)
from scripts.train_ptv3_candidate_token_ranker_v43 import hardest_negative_loss


def _memory() -> dict:
    torch.manual_seed(4)
    return {
        "local_backbone_features": torch.randn(1, 4, 3, 8),
        "local_point_locs": torch.randn(1, 4, 3, 3),
        "local_point_distance": torch.rand(1, 4, 3),
        "local_point_mask": torch.ones(1, 4, 3, dtype=torch.bool),
        "local_shell_index": torch.zeros(1, 4, 3, dtype=torch.long),
        "local_semantic_features": torch.randn(1, 4, 3, 6),
        "local_semantic_mask": torch.ones(1, 4, 3, dtype=torch.bool),
        "query_locs": torch.randn(1, 4, 6),
        "query_valid": torch.ones(1, 4, dtype=torch.bool),
        "candidate_is_object": torch.tensor([[False, False, True, True]]),
    }


def test_v66_ptv3_zero_is_exact_zero_despite_candidate_type() -> None:
    model = CandidateLocalPTV3TypeRankerV66(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    ).eval()
    memory = _memory()
    memory["local_backbone_features"].zero_()
    output = model(memory, torch.tensor([0]), return_attention=True)
    assert torch.equal(output["logits"], torch.zeros_like(output["logits"]))
    assert torch.equal(
        output["candidate_type_logits"],
        torch.zeros_like(output["candidate_type_logits"]),
    )


def test_v66_zero_type_logits_are_cardinality_invariant() -> None:
    model = CandidateLocalPTV3TypeRankerV66(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    ).eval()
    memory = _memory()
    memory["candidate_is_object"] = torch.tensor([[False, True, True, True]])
    memory["local_backbone_features"].zero_()
    output = model(memory, torch.tensor([0]), return_attention=True)
    assert torch.equal(
        output["candidate_type_logits"],
        torch.zeros_like(output["candidate_type_logits"]),
    )


def test_v66_exposes_two_type_logits_and_keeps_candidate_shape() -> None:
    model = CandidateLocalPTV3TypeRankerV66(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    ).eval()
    output = model(_memory(), torch.tensor([1]), return_attention=True)
    assert output["logits"].shape == (1, 4)
    assert output["candidate_type_logits"].shape == (1, 2)
    assert output["candidate_type_present"].tolist() == [[True, True]]


def test_v66_type_logits_remain_finite_when_one_type_lacks_points() -> None:
    model = CandidateLocalPTV3TypeRankerV66(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    ).eval()
    memory = _memory()
    memory["local_point_mask"][:, 2:].zero_()
    memory["local_semantic_mask"][:, 2:].zero_()
    output = model(memory, torch.tensor([1]), return_attention=True)
    assert torch.isfinite(output["candidate_type_logits"]).all()
    assert output["candidate_type_present"].tolist() == [[True, True]]


def test_hierarchical_single_candidate_ranking_zero_is_finite() -> None:
    logits = torch.tensor([[2.0, float("-inf"), float("-inf")]], requires_grad=True)
    loss = hardest_negative_loss(logits, torch.tensor([0]), margin=0.2)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad[0, 0])
