import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_calibrated_confidence_logit_fusion_v108 import (
    FrozenV102CalibratedConfidenceLogitFusionV108,
    V108_MAX_ABS_LOGIT_SCALE,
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


def _residual(fusion, score, type_score):
    memory = {
        "query_valid": torch.tensor([[True, True, True, True]]),
        "local_has_evidence": torch.tensor([[True, True, True, True]]),
        "ranker_score": score,
        "ranker_type_logits": type_score,
    }
    return fusion.residuals(
        memory,
        torch.tensor([0]),
        real_object_mask=torch.tensor([[True, True, False, False]]),
        baseline_ground_logits=torch.tensor([[0.0, 1.0, 0.5, -0.5]]),
        baseline_decision_logits=torch.tensor([[0.25, 0.75]]),
        gate_mode="public",
    )


def test_v108_is_exact_identity_at_initialization_and_ptv3_zero() -> None:
    fusion = FrozenV102CalibratedConfidenceLogitFusionV108(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    initial = _residual(
        fusion, torch.tensor([[3.0, 1.0, 2.0, 0.0]]), torch.tensor([[1.0, 3.0]])
    )
    assert torch.equal(initial["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(initial["decision_delta"], torch.zeros(1, 2))
    with torch.no_grad():
        for name, parameter in fusion.named_parameters():
            if not name.startswith("ranker."):
                parameter.fill_(2.0)
    zero = _residual(fusion, torch.zeros(1, 4), torch.zeros(1, 2))
    assert torch.equal(zero["ground_delta"], torch.zeros(1, 4))
    assert torch.equal(zero["decision_delta"], torch.zeros(1, 2))


def test_v108_expands_v105_gate_range_without_new_parameters() -> None:
    fusion = FrozenV102CalibratedConfidenceLogitFusionV108(
        _FrozenRanker(), ranker_checkpoint_sha256="abc"
    )
    with torch.no_grad():
        fusion.object_ground_gate.scale_raw.fill_(8.0)
        fusion.object_ground_gate.bias.fill_(8.0)
    result = _residual(
        fusion, torch.tensor([[3.0, 1.0, 2.0, 0.0]]), torch.tensor([[1.0, 3.0]])
    )
    gate = float(result["object_gate"].detach())
    assert 3.9 < gate <= V108_MAX_ABS_LOGIT_SCALE
    reported = float(fusion.public_parameters()["object_ground"]["scale"].detach())
    assert 3.9 < reported <= V108_MAX_ABS_LOGIT_SCALE
    legacy_scalar = float(fusion.public_fusion_scale().detach())
    assert 3.9 < legacy_scalar <= V108_MAX_ABS_LOGIT_SCALE
    assert fusion.audit()["trainable_parameter_count"] == 18
