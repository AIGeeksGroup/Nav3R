import torch

from nav3r.integration.ptv3_candidate_goal_type_ranker_v104 import (
    CandidateLocalPTV3GoalTypeRankerV104,
)


def _memory() -> dict:
    torch.manual_seed(104)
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


def test_v104_exposes_goal_score_coupled_type_logits() -> None:
    model = CandidateLocalPTV3GoalTypeRankerV104(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    ).eval()
    output = model(_memory(), torch.tensor([1]), return_attention=True)
    assert output["logits"].shape == (1, 4)
    assert output["candidate_type_logits"].shape == (1, 2)
    assert model.audit()["ground_and_type_evidence_score_shared"] is True
    assert not hasattr(model, "type_context_score")


def test_v104_ptv3_zero_is_exact_zero_for_candidate_and_type() -> None:
    model = CandidateLocalPTV3GoalTypeRankerV104(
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
