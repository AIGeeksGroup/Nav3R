import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_predicted_class_logit_fusion_v115 import (
    FrozenV102PredictedClassLogitFusionV115,
    V115_ADAPTER_SCHEMA,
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


def _run(decision_logits, score=None):
    fusion = FrozenV102PredictedClassLogitFusionV115(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    with torch.no_grad():
        for name, parameter in fusion.named_parameters():
            if not name.startswith("ranker."):
                parameter.fill_(2.0)
    memory = {
        "query_valid": torch.tensor([[True, True, True, True]]),
        "local_has_evidence": torch.tensor([[True, True, True, True]]),
        "ranker_score": (
            torch.tensor([[3.0, 1.0, 2.0, 0.0]]) if score is None else score
        ),
        "ranker_type_logits": torch.tensor([[1.0, 3.0]]),
    }
    return fusion, fusion.residuals(
        memory,
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        baseline_ground_logits=torch.tensor([[0.0, 1.0, 0.5, -0.5]]),
        baseline_decision_logits=decision_logits,
        gate_mode="public",
    )


def test_v115_only_reranks_frozen_mtu3d_predicted_object_class() -> None:
    fusion, result = _run(torch.tensor([[0.25, 0.75]]))
    assert torch.count_nonzero(result["ground_delta"][0, :2]) > 0
    assert torch.equal(result["ground_delta"][0, 2:], torch.zeros(2))
    assert result["frozen_mtu3d_predicted_type"].item() == 1
    audit = fusion.audit()
    assert audit["schema"] == V115_ADAPTER_SCHEMA
    assert audit["official_mtu3d_selection_order_aligned"]


def test_v115_only_reranks_frozen_mtu3d_predicted_frontier_class() -> None:
    _, result = _run(torch.tensor([[0.75, 0.25]]))
    assert torch.equal(result["ground_delta"][0, :2], torch.zeros(2))
    assert torch.count_nonzero(result["ground_delta"][0, 2:]) > 0
    assert result["frozen_mtu3d_predicted_type"].item() == 0


def test_v115_ptv3_zero_is_exact_frozen_mtu3d_identity() -> None:
    _, result = _run(
        torch.tensor([[0.25, 0.75]]), score=torch.zeros(1, 4)
    )
    assert torch.equal(result["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(result["decision_delta"], torch.zeros(1, 2))
