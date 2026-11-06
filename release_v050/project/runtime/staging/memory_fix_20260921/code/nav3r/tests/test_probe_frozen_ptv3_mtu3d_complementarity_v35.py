from __future__ import annotations

import torch

from scripts.probe_frozen_ptv3_mtu3d_complementarity_v35 import (
    _evaluate,
    _select_global_alpha,
)


def _baseline():
    return {
        "ground": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        "decision": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        "target": torch.tensor([1, 0]),
        "decision_target": torch.tensor([1, 0]),
        "valid": torch.ones(2, 2, dtype=torch.bool),
        "scene": ["a", "b"],
        "identity": ["a:0", "b:0"],
    }


def test_global_alpha_is_nonnegative_and_fit_without_controls():
    baseline = _baseline()
    point = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])
    selected = _select_global_alpha(baseline, point)
    assert selected["alpha"] > 0.0
    assert selected["training_ground_cross_entropy"] < selected[
        "baseline_training_ground_cross_entropy"
    ]
    assert selected["selected_using_controls"] is False
    assert selected["selected_using_selection_scenes"] is False


def test_zero_point_condition_is_exact_frozen_baseline():
    baseline = _baseline()
    first = _evaluate(baseline, None, 0.0, condition="baseline")
    second = _evaluate(
        baseline, torch.randn(2, 2), 0.0, condition="zero_point_evidence"
    )
    for key in (
        "mean_loss",
        "ground_cross_entropy",
        "ground_accuracy",
        "decision_accuracy",
        "joint_accuracy",
    ):
        assert first[key] == second[key]
    assert [record["ground_prediction"] for record in first["records"]] == [
        record["ground_prediction"] for record in second["records"]
    ]
