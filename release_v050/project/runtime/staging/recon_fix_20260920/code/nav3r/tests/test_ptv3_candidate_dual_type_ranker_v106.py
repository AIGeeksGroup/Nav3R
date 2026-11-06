import torch

from nav3r.integration.ptv3_candidate_dual_type_ranker_v106 import (
    CandidateLocalPTV3DualTypeRankerV106,
)


def _memory(features):
    batch, candidates, tokens, point_dim = features.shape
    return {
        "local_backbone_features": features,
        "local_semantic_features": torch.randn(batch, candidates, tokens, 6),
        "local_semantic_mask": torch.ones(batch, candidates, tokens, dtype=torch.bool),
        "local_point_locs": torch.randn(batch, candidates, tokens, 3),
        "local_point_distance": torch.rand(batch, candidates, tokens),
        "local_shell_index": torch.zeros(batch, candidates, tokens, dtype=torch.long),
        "local_point_mask": torch.ones(batch, candidates, tokens, dtype=torch.bool),
        "query_valid": torch.ones(batch, candidates, dtype=torch.bool),
        "query_locs": torch.randn(batch, candidates, 6),
        "candidate_is_object": torch.tensor([[True, True, False, False]]),
    }


def test_v106_exposes_both_type_evidence_sources() -> None:
    model = CandidateLocalPTV3DualTypeRankerV106(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    )
    output = model(
        _memory(torch.randn(1, 4, 3, 8)),
        torch.tensor([0]),
        return_attention=True,
    )
    assert output["candidate_type_logits"].shape == (1, 2)
    assert output["auxiliary_type_logits"].shape == (1, 2)
    assert output["goal_score_type_logits"].shape == (1, 2)
    assert output["goal_type_evidence_scale"] > 0
    assert model.audit()["dual_type_evidence"] is True


def test_v106_zero_ptv3_is_exact_zero_for_ground_and_type() -> None:
    model = CandidateLocalPTV3DualTypeRankerV106(
        point_feature_dim=8, semantic_feature_dim=6, rank=8, num_heads=2
    )
    memory = _memory(torch.zeros(1, 4, 3, 8))
    memory["local_semantic_features"].zero_()
    memory["local_point_locs"].zero_()
    memory["local_point_distance"].zero_()
    output = model(memory, torch.tensor([0]), return_attention=True)
    assert torch.equal(output["logits"], torch.zeros(1, 4))
    assert torch.equal(output["candidate_type_logits"], torch.zeros(1, 2))
