from __future__ import annotations

import pytest

from scripts.train_candidate_local_ptv3_mtu3d_v25 import (
    CONTROL_MODES,
    causal_selection_objective,
    checkpoint_improves,
    fixed_derangement,
    mean_control_value,
)


def test_wrong_scene_pairing_is_fixed_derangement():
    mapping = fixed_derangement(["scene_c", "scene_a", "scene_b"])
    assert mapping == {
        "scene_a": "scene_b",
        "scene_b": "scene_c",
        "scene_c": "scene_a",
    }
    assert all(target != source for target, source in mapping.items())


def test_control_aggregation_requires_and_averages_every_fixed_control():
    values = {
        "ptv3_zero_content": 1.0,
        "spatial_feature_shuffle": 2.0,
        "wrong_scene": 6.0,
    }
    assert tuple(values) == CONTROL_MODES
    assert mean_control_value(values) == pytest.approx(3.0)
    with pytest.raises(KeyError):
        mean_control_value({"wrong_scene": 1.0})


def test_causal_selection_uses_mean_control_and_consistency():
    objective = causal_selection_objective(
        correct_loss=0.8,
        control_mean_loss=1.0,
        control_consistency=0.2,
        margin=0.02,
        consistency_weight=0.5,
        contrastive_weight=0.25,
    )
    assert objective == pytest.approx(0.9)
    violated = causal_selection_objective(
        correct_loss=1.1,
        control_mean_loss=1.0,
        control_consistency=0.2,
        margin=0.02,
        consistency_weight=0.5,
        contrastive_weight=0.25,
    )
    assert violated == pytest.approx(1.23)


def test_checkpoint_selection_is_loss_first_with_accuracy_tiebreak():
    best = {
        "selection_objective": 1.0,
        "correct_joint_accuracy": 0.5,
        "correct_ground_accuracy": 0.6,
        "correct_decision_accuracy": 0.7,
    }
    lower_loss = dict(best, selection_objective=0.9, correct_joint_accuracy=0.0)
    assert checkpoint_improves(lower_loss, best, tolerance=1.0e-5)
    higher_accuracy = dict(best, correct_joint_accuracy=0.6)
    assert checkpoint_improves(higher_accuracy, best, tolerance=1.0e-5)
    higher_loss = dict(best, selection_objective=1.1, correct_joint_accuracy=1.0)
    assert not checkpoint_improves(higher_loss, best, tolerance=1.0e-5)
