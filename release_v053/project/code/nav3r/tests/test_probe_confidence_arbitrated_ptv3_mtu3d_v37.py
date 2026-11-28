from __future__ import annotations

import torch

from scripts.probe_confidence_arbitrated_ptv3_mtu3d_v37 import (
    coupled_decision_logits,
    gated_residual,
    select_threshold,
)


def _baseline():
    return {
        "ground": torch.tensor([[2.0, 0.0], [2.0, 0.0]]),
        "decision": torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        "target": torch.tensor([1, 0]),
        "decision_target": torch.tensor([1, 1]),
        "valid": torch.ones(2, 2, dtype=torch.bool),
        "candidate_is_object": torch.tensor(
            [[False, True], [False, True]], dtype=torch.bool
        ),
        "scene": ["a", "b"],
        "identity": ["a:0", "b:0"],
    }


def test_infinite_threshold_is_exact_mtu3d_baseline():
    baseline = _baseline()
    point = torch.tensor([[0.0, 4.0], [0.0, 4.0]])
    residual, switch = gated_residual(baseline, point, float("inf"))
    assert torch.equal(residual, torch.zeros_like(residual))
    assert not bool(switch.any())
    assert torch.equal(baseline["ground"] + residual, baseline["ground"])


def test_zero_threshold_switches_only_when_predictions_disagree():
    baseline = _baseline()
    point = torch.tensor([[0.0, 4.0], [4.0, 0.0]])
    residual, switch = gated_residual(baseline, point, 0.0)
    assert switch.tolist() == [True, False]
    assert (baseline["ground"] + residual).argmax(-1).tolist() == [1, 0]


def test_threshold_selection_can_choose_conservative_correcting_gate():
    baseline = _baseline()
    # Row 0 needs point correction with a large margin.  Row 1 is already
    # correct and the disagreeing point branch has only a small margin.
    point = torch.tensor([[0.0, 8.0], [0.0, 0.1]])
    selected = select_threshold(baseline, point)
    residual, switch = gated_residual(baseline, point, selected["threshold"])
    assert switch.tolist() == [True, False]
    assert (baseline["ground"] + residual).argmax(-1).tolist() == [1, 0]
    assert selected["controls_used"] is False
    assert selected["external_scenes_used"] is False


def test_v38_class_constraint_uses_frozen_decision_prediction_not_label():
    baseline = _baseline()
    # Frozen decision predicts object (1) in both rows.  A point top-1 on the
    # frontier candidate is rejected; an object top-1 is allowed.
    point = torch.tensor([[9.0, 4.0], [0.0, 4.0]])
    residual, switch = gated_residual(
        baseline, point, 0.0, class_consistent=True
    )
    combined = baseline["ground"] + residual
    assert switch.tolist() == [False, True]
    assert combined.argmax(-1).tolist() == [0, 1]
    assert torch.isfinite(combined).any(dim=-1).all()


def test_v40_couples_decision_only_for_switched_candidate_class():
    baseline = _baseline()
    baseline["decision"] = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    point = torch.tensor([[0.0, 4.0], [4.0, 0.0]])
    residual, switch = gated_residual(baseline, point, 0.0)
    coupled = coupled_decision_logits(baseline, residual, switch)
    assert switch.tolist() == [True, False]
    assert coupled.argmax(-1).tolist() == [1, 0]
    assert torch.equal(coupled[1], baseline["decision"][1])
    assert torch.isfinite(coupled).all()
