import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_confidence_logit_fusion_v105 import (
    FrozenV102ConfidenceLogitFusionV105,
    embed_frozen_v102_ranker,
    load_embedded_frozen_v102_ranker,
)
from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
    CandidateLocalPTV3MaxTypeRankerV107,
)


class _FrozenRanker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, memory, category, *, return_attention=False):
        del category, return_attention
        return {
            "logits": memory["ranker_score"] * self.weight,
            "candidate_type_logits": memory["ranker_type_logits"] * self.weight,
            "candidate_type_present": torch.ones(1, 2, dtype=torch.bool),
        }

    def audit(self):
        return {"fake": True}


def _memory(score=None, type_logits=None, evidence=None):
    return {
        "query_valid": torch.tensor([[True, True, True, True]]),
        "local_has_evidence": (
            torch.tensor([[True, True, True, True]])
            if evidence is None
            else evidence
        ),
        "ranker_score": (
            torch.tensor([[3.0, 1.0, 2.0, 0.0]]) if score is None else score
        ),
        "ranker_type_logits": (
            torch.tensor([[1.0, 3.0]]) if type_logits is None else type_logits
        ),
    }


def _residual(fusion, memory, mode="public"):
    return fusion.residuals(
        memory,
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        baseline_ground_logits=torch.tensor([[0.0, 1.0, 0.5, -0.5]]),
        baseline_decision_logits=torch.tensor([[0.25, 0.75]]),
        gate_mode=mode,
    )


def test_v105_initialization_is_exact_frozen_mtu3d_identity() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    result = _residual(fusion, _memory())
    assert torch.equal(result["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(result["decision_delta"], torch.zeros(1, 2))
    assert all(not parameter.requires_grad for parameter in fusion.ranker.parameters())
    assert fusion.audit()["trainable_parameter_count"] == 18


def test_v105_public_gate_varies_by_state_features_after_training() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    with torch.no_grad():
        fusion.object_ground_gate.scale_raw.fill_(1.0)
        fusion.object_ground_gate.feature_weight.copy_(
            torch.tensor([2.0, 0.0, 0.0, 0.0])
        )
    confident = _residual(fusion, _memory())["object_gate"]
    flat = _residual(
        fusion,
        _memory(score=torch.tensor([[1.0, 1.0, 2.0, 0.0]])),
    )["object_gate"]
    assert confident > flat


def test_v105_legacy_public_scale_is_largest_absolute_head_scale() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    with torch.no_grad():
        fusion.object_ground_gate.scale_raw.fill_(0.2)
        fusion.frontier_ground_gate.scale_raw.fill_(-0.7)
        fusion.decision_gate.scale_raw.fill_(0.4)
    expected = torch.tanh(torch.tensor(0.7))
    assert torch.allclose(fusion.public_fusion_scale(), expected)


def test_v105_decision_coverage_tracks_evidence_per_candidate_type() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    result = _residual(
        fusion,
        _memory(evidence=torch.tensor([[True, True, False, False]])),
    )
    assert result["decision_features"][0, 3] == 0.5


def test_v105_ptv3_zero_and_no_evidence_are_exact_zero_residuals() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    with torch.no_grad():
        for parameter in fusion.parameters():
            if parameter.requires_grad:
                parameter.fill_(2.0)
    zero = _residual(
        fusion,
        _memory(score=torch.zeros(1, 4), type_logits=torch.zeros(1, 2)),
    )
    assert torch.equal(zero["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(zero["decision_delta"], torch.zeros(1, 2))
    empty = _residual(
        fusion,
        _memory(
            score=torch.zeros(1, 4),
            type_logits=torch.zeros(1, 2),
            evidence=torch.zeros(1, 4, dtype=torch.bool),
        ),
    )
    assert torch.equal(empty["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(empty["decision_delta"], torch.zeros(1, 2))


def test_v105_raw_mode_exposes_nonzero_point_residual() -> None:
    fusion = FrozenV102ConfidenceLogitFusionV105(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    result = _residual(fusion, _memory(), mode="raw")
    assert not torch.equal(result["ground_delta"], torch.zeros(1, 4))
    assert not torch.equal(result["decision_delta"], torch.zeros(1, 2))


def test_v105_embedded_v107_ranker_round_trip_is_exact_and_frozen() -> None:
    ranker = CandidateLocalPTV3MaxTypeRankerV107(rank=8, num_heads=2)
    embedded = embed_frozen_v102_ranker(
        ranker,
        ranker_variant="v107_max_type_hierarchical",
        source_checkpoint_sha256="ranker-sha",
    )
    restored = load_embedded_frozen_v102_ranker(embedded)
    assert isinstance(restored, CandidateLocalPTV3MaxTypeRankerV107)
    assert restored.audit() == ranker.audit()
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    for name, value in ranker.state_dict().items():
        assert torch.equal(restored.state_dict()[name], value)
