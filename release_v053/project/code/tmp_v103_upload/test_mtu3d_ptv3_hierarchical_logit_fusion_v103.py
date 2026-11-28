import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
    FrozenV102HierarchicalLogitFusionV103,
)
from scripts.train_mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
    complementarity_summary,
)


class _FrozenRanker(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, memory, category, *, return_attention=False):
        del category, return_attention
        score = memory["ranker_score"] * self.weight
        type_logits = memory["ranker_type_logits"] * self.weight
        return {
            "logits": score,
            "candidate_type_logits": type_logits,
            "candidate_type_present": torch.ones_like(type_logits).bool(),
        }

    def audit(self):
        return {"fake": True}


def _memory(score=None, type_logits=None):
    return {
        "query_valid": torch.tensor([[True, True, True, True]]),
        "local_has_evidence": torch.tensor([[True, True, True, True]]),
        "ranker_score": (
            torch.tensor([[3.0, 1.0, 2.0, 0.0]]) if score is None else score
        ),
        "ranker_type_logits": (
            torch.tensor([[1.0, 3.0]]) if type_logits is None else type_logits
        ),
    }


def test_v103_zero_public_gates_and_query_hook_are_exact_identity() -> None:
    fusion = FrozenV102HierarchicalLogitFusionV103(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    query = torch.randn(1, 4, 8)
    assert torch.equal(fusion(2, query, {}), query)
    result = fusion.residuals(
        _memory(),
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        gate_mode="public",
    )
    assert torch.equal(result["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(result["decision_delta"], torch.zeros(1, 2))
    assert not fusion.ranker.weight.requires_grad


def test_v103_raw_uses_ground_and_decision_point_evidence() -> None:
    fusion = FrozenV102HierarchicalLogitFusionV103(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    result = fusion.residuals(
        _memory(),
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        gate_mode="raw",
    )
    assert result["ground_delta"][0, 0] > result["ground_delta"][0, 1]
    assert result["ground_delta"][0, 2] > result["ground_delta"][0, 3]
    assert result["decision_delta"][0, 1] > result["decision_delta"][0, 0]


def test_v103_zero_ptv3_ranker_is_exact_zero_residual() -> None:
    fusion = FrozenV102HierarchicalLogitFusionV103(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    result = fusion.residuals(
        _memory(torch.zeros(1, 4), torch.zeros(1, 2)),
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        gate_mode="raw",
    )
    assert torch.equal(result["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(result["decision_delta"], torch.zeros(1, 2))


def test_v103_complementarity_counts_rescued_and_lost_states() -> None:
    baseline = [
        {"identity": "a", "prediction": "0:1", "ground_correct": 1, "decision_correct": 1, "joint_correct": 1},
        {"identity": "b", "prediction": "0:2", "ground_correct": 0, "decision_correct": 1, "joint_correct": 0},
        {"identity": "c", "prediction": "1:3", "ground_correct": 1, "decision_correct": 0, "joint_correct": 0},
        {"identity": "d", "prediction": "1:4", "ground_correct": 0, "decision_correct": 0, "joint_correct": 0},
    ]
    fused = [
        {"identity": "a", "prediction": "0:1", "ground_correct": 1, "decision_correct": 1, "joint_correct": 1},
        {"identity": "b", "prediction": "1:2", "ground_correct": 1, "decision_correct": 1, "joint_correct": 1},
        {"identity": "c", "prediction": "1:3", "ground_correct": 0, "decision_correct": 1, "joint_correct": 0},
        {"identity": "d", "prediction": "1:5", "ground_correct": 0, "decision_correct": 0, "joint_correct": 0},
    ]
    summary = complementarity_summary(baseline, fused)
    assert summary["record_count"] == 4
    assert summary["joint_prediction_change_rate"] == 0.5
    assert summary["ground_correct"]["fused_only_correct"] == 0.25
    assert summary["ground_correct"]["baseline_only_correct"] == 0.25
    assert summary["joint_correct"]["either_correct_oracle"] == 0.5
