from __future__ import annotations

import pytest
from pathlib import Path

from scripts import aggregate_objectnav_v80_oof12 as module


SCRIPT = Path("scripts/aggregate_objectnav_v80_oof12.py")


def _row(identity: str, scene: str, *, loss: float, correct: int, prediction: int):
    return {
        "identity": identity,
        "scene": scene,
        "loss": loss,
        "ground_correct": correct,
        "decision_correct": 1,
        "joint_correct": correct,
        "ground_prediction": prediction,
        "decision_prediction": 1,
    }


def test_oof12_uses_only_untouched_folds_and_fixed_three_seeds():
    assert module.FOLDS == (1, 2, 3, 4)
    assert module.SEEDS == (42, 123, 777)
    assert module.PHASE1_HYPERPARAMETERS[
        "defer_external_causal_evaluation"
    ] is True
    assert module.PHASE2_HYPERPARAMETERS[
        "defer_external_causal_evaluation"
    ] is False


def test_paired_effect_is_scene_clustered_and_has_expected_direction():
    correct = [
        _row("a", "s1", loss=1.0, correct=1, prediction=0),
        _row("b", "s2", loss=2.0, correct=1, prediction=0),
    ]
    control = [
        _row("a", "s1", loss=3.0, correct=0, prediction=1),
        _row("b", "s2", loss=4.0, correct=0, prediction=1),
    ]
    effect = module.paired_effect(correct, control, seed=7)
    assert effect["scene_count"] == 2
    assert effect["loss_advantage"] == 2.0
    assert effect["ground_gain"] == 1.0
    assert effect["joint_gain"] == 1.0
    assert effect["prediction_change_rate"] == 1.0
    assert effect["loss_advantage_scene_bootstrap_ci95"]["low"] == 2.0


def test_paired_effect_rejects_duplicate_identity_instead_of_overwriting_it():
    duplicated = [
        _row("a", "s1", loss=1.0, correct=1, prediction=0),
        _row("a", "s1", loss=1.0, correct=1, prediction=0),
    ]
    with pytest.raises(RuntimeError, match="duplicate identities"):
        module.paired_effect(duplicated, duplicated, seed=7)


def test_summary_reports_object_only_semantic_auxiliary():
    rows = [
        {
            **_row("a", "s1", loss=1.0, correct=1, prediction=0),
            "semantic_aux_ground_correct": 1,
            "semantic_aux_ground_loss": 0.2,
        },
        _row("b", "s1", loss=2.0, correct=0, prediction=1),
    ]
    summary = module.summarize(rows)
    assert summary["ground_accuracy"] == 0.5
    assert summary["semantic_aux_object_sample_count"] == 1
    assert summary["semantic_aux_object_ground_accuracy"] == 1.0


def test_step0_rollback_is_valid_but_must_match_unchanged_trainable_state():
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'int(report["best_step"]) > 0' in source
    assert 'frozen.get("trainable_bridge_state_changed")' in source
    assert '"frozen_integrity_passed",' not in source
