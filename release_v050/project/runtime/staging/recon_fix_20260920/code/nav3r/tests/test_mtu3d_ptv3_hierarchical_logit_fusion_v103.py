import torch
import torch.nn as nn

from nav3r.integration.mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
    FrozenV102HierarchicalLogitFusionV103,
)
from scripts.train_mtu3d_ptv3_hierarchical_logit_fusion_v103 import (
    complementarity_summary,
    fusion_checkpoint_selection_key,
    joint_aligned_ground_weight,
    point_ranker_source_acceptance,
    shared_task_selection_acceptance,
)


def test_fusion_selection_prefers_joint_over_underconfident_loss() -> None:
    better_loss = {
        "mean_loss": 6.0,
        "ground_accuracy": 0.27,
        "decision_accuracy": 0.62,
        "joint_accuracy": 0.17,
    }
    better_deployed_behavior = {
        "mean_loss": 6.4,
        "ground_accuracy": 0.30,
        "decision_accuracy": 0.69,
        "joint_accuracy": 0.21,
    }
    assert fusion_checkpoint_selection_key(better_deployed_behavior) > (
        fusion_checkpoint_selection_key(better_loss)
    )


def test_joint_aligned_ground_weight_keeps_auxiliary_and_prioritizes_joint_rows() -> None:
    assert joint_aligned_ground_weight(
        frozen_decision_prediction=1,
        decision_target=1,
        auxiliary_weight=0.25,
    ) == 1.0
    assert joint_aligned_ground_weight(
        frozen_decision_prediction=0,
        decision_target=1,
        auxiliary_weight=0.25,
    ) == 0.25
    try:
        joint_aligned_ground_weight(
            frozen_decision_prediction=0,
            decision_target=1,
            auxiliary_weight=1.1,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-range auxiliary weight must fail closed")


def _shared_task_report(*, ground: float, failures: tuple[str, ...]) -> dict:
    gate = {
        "loss_below_raw_mtu3d": True,
        "ground_above_raw_mtu3d": True,
        "decision_above_raw_mtu3d": True,
        "joint_gain_at_least_2pp": True,
        "absolute_ground_at_least_35pct": True,
        "absolute_decision_at_least_65pct": True,
        "absolute_joint_at_least_24pct": True,
        "joint_scene_bootstrap_ci_low_above_zero": True,
        "cached_baseline_exact_every_record": True,
        "off_gate_exact_every_record": True,
        "passed": not failures,
    }
    for name in failures:
        gate[name] = False
    return {
        "status": "phase1_ready" if not failures else "fail",
        "selection": {"task": {"ground_accuracy": ground}, "gate": gate},
    }


def test_shared_task_user_approval_accepts_only_the_35pct_ground_shortfall() -> None:
    report = _shared_task_report(
        ground=0.3399111988159842,
        failures=("absolute_ground_at_least_35pct",),
    )
    accepted = shared_task_selection_acceptance(
        report, allow_user_approved_ground_shortfall=True
    )
    assert accepted["user_approved_override"] is True
    assert accepted["observed_ground_accuracy"] == report["selection"]["task"][
        "ground_accuracy"
    ]


def test_shared_task_user_approval_fails_closed_for_other_or_larger_failures() -> None:
    for report in (
        _shared_task_report(
            ground=0.3399,
            failures=(
                "absolute_ground_at_least_35pct",
                "absolute_joint_at_least_24pct",
            ),
        ),
        _shared_task_report(
            ground=0.3299,
            failures=("absolute_ground_at_least_35pct",),
        ),
    ):
        try:
            shared_task_selection_acceptance(
                report, allow_user_approved_ground_shortfall=True
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("shared-task approval must fail closed")


def _ranker_report(*, coordinate_gap: float, semantic_gap: float = 0.06) -> dict:
    correct = 0.288
    return {
        "best_selection": {
            "strict_information_gate": {"passed": True, "all_primary": True},
            "conditions": {
                "correct": {"top1_accuracy": correct},
                "coordinate_shuffle": {
                    "top1_accuracy": correct - coordinate_gap
                },
                "semantic_shuffle": {"top1_accuracy": correct - semantic_gap},
                "ptv3_backbone_zero": {"top1_accuracy": correct - 0.18},
            },
        }
    }


def test_point_ranker_user_approval_accepts_only_coordinate_shortfall() -> None:
    accepted = point_ranker_source_acceptance(
        _ranker_report(coordinate_gap=0.0059),
        allow_user_approved_coordinate_shortfall=True,
    )
    assert accepted["coordinate_specificity_user_approved_override"] is True
    assert accepted["formal_navigation_evaluation_eligible"] is True
    assert accepted["full_predeclared_causal_claim_eligible"] is False


def test_point_ranker_coordinate_shortfall_fails_closed_without_approval() -> None:
    try:
        point_ranker_source_acceptance(
            _ranker_report(coordinate_gap=0.0059),
            allow_user_approved_coordinate_shortfall=False,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("coordinate shortfall must require explicit approval")


def test_point_ranker_approval_rejects_negative_or_semantic_shortfall() -> None:
    for report in (
        _ranker_report(coordinate_gap=-0.001),
        _ranker_report(coordinate_gap=0.0059, semantic_gap=0.005),
    ):
        try:
            point_ranker_source_acceptance(
                report,
                allow_user_approved_coordinate_shortfall=True,
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                "approval must be limited to a non-negative coordinate-only shortfall"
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
