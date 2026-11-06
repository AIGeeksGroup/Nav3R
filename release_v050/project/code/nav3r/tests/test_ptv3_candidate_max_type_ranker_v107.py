import torch

from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
    CandidateLocalPTV3MaxTypeRankerV107,
)


def test_v107_aggregate_uses_strict_max_per_type() -> None:
    score = torch.tensor([[1.0, 4.0, 2.0, 3.0]])
    candidate_type = torch.tensor([[0, 0, 1, 1]])
    valid = torch.ones_like(candidate_type, dtype=torch.bool)
    values, present = CandidateLocalPTV3MaxTypeRankerV107._aggregate(
        score, candidate_type, valid
    )
    assert torch.equal(values, torch.tensor([[4.0, 3.0]]))
    assert bool(present.all())


def test_v107_aggregate_zero_stays_exact_zero() -> None:
    score = torch.zeros(1, 4)
    candidate_type = torch.tensor([[0, 0, 1, 1]])
    valid = torch.ones_like(candidate_type, dtype=torch.bool)
    values, _ = CandidateLocalPTV3MaxTypeRankerV107._aggregate(
        score, candidate_type, valid
    )
    assert torch.equal(values, torch.zeros(1, 2))
    assert (
        CandidateLocalPTV3MaxTypeRankerV107(rank=8, num_heads=2)
        .audit()["type_candidate_aggregation"]
        == "strict_within_type_max"
    )
