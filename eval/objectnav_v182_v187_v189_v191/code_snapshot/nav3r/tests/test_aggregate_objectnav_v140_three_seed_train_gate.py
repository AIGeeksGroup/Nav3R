import json
from pathlib import Path

import pytest

from scripts.aggregate_objectnav_v140_three_seed_train_gate import (
    EXPECTED_CONDITIONS,
    STRICT_GATE_KEYS,
    aggregate,
)


def report(path: Path, seed: int) -> tuple[Path, dict]:
    conditions = {
        name: {
            "mean_loss": 1.0 if name == "correct" else 2.0,
            "top1_accuracy": 0.6 if name == "correct" else 0.4,
            "type_decision_accuracy": 0.7 if name == "correct" else 0.5,
            "joint_accuracy": 0.5 if name == "correct" else 0.3,
        }
        for name in EXPECTED_CONDITIONS
    }
    paired = {
        name: {
            "loss_margin_positive_means_correct_better": 1.0,
            "loss_margin_scene_bootstrap_ci95": {"low": 0.1, "high": 1.5},
            "top1_gain_positive_means_correct_better": 0.2,
            "type_accuracy_gain_positive_means_correct_better": 0.2,
            "joint_accuracy_gain_positive_means_correct_better": 0.2,
            "prediction_change_rate": 0.5,
        }
        for name in EXPECTED_CONDITIONS[1:]
    }
    payload = {
        "schema": "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102",
        "status": "complete",
        "ranker_variant": "v140_geometric_shell_hierarchical",
        "hyperparameters": {"seed": seed, "steps": 24000},
        "split_protocol": {"fold_count": 1, "selection_scene_count": 29},
        "predeclared_thresholds": {"ground": 0.03},
        "selection_scenes": ["a", "b"],
        "training_scenes": ["c", "d"],
        "label_files": ["labels.jsonl"],
        "model_audit": {"schema": "v140", "geometry": True},
        "checkpoint_selection_objective": "correct_only",
        "checkpoint_selection_uses_controls": False,
        "selection_controls_evaluated_only_after_checkpoint_freeze": True,
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "frozen_cached_ptv3_features_read_only": True,
        "teacher_labels_used_only_for_supervised_training": True,
        "selected_ranker_state_changed_from_initialization": True,
        "mtu3d_loaded_or_trained": False,
        "ptv3_backbone_loaded_or_trained": False,
        "second_language_model_loaded_or_trained": False,
        "goal_coordinates_used": False,
        "teacher_used_to_control_rollout": False,
        "external_used_for_optimization_or_checkpoint_selection": False,
        "optimizer_steps": 3000,
        "nonzero_ranker_gradient_steps": 24000,
        "best_step": 16000,
        "checkpoint": str(path.with_suffix(".pt")),
        "best_selection": {
            "conditions": conditions,
            "paired_causal_effects": paired,
            "controls_evaluated": True,
            "record_count": 2027,
            "strict_information_gate": {key: True for key in STRICT_GATE_KEYS},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


def test_three_seed_v140_gate_passes_only_identical_strict_protocol(
    tmp_path: Path,
) -> None:
    reports = [report(tmp_path / f"{seed}.json", seed) for seed in (42, 123, 777)]
    output = aggregate(reports)
    assert output["status"] == "pass"
    assert output["all_three_seed_strict_gates_passed"] is True
    assert output["condition_mean_std"]["correct"]["top1_accuracy"]["mean"] == 0.6
    assert output["wrong_scene_three_replica_mean_std"]["top1_accuracy"][
        "mean"
    ] == pytest.approx(0.4)


def test_three_seed_v140_gate_rejects_one_bad_coordinate_gate(
    tmp_path: Path,
) -> None:
    reports = [report(tmp_path / f"{seed}.json", seed) for seed in (42, 123, 777)]
    reports[1][1]["best_selection"]["strict_information_gate"][
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle"
    ] = False
    reports[1][0].write_text(json.dumps(reports[1][1]), encoding="utf-8")
    output = aggregate(reports)
    assert output["status"] == "fail"
    assert "seed123:strict_information_gate" in output["failures"]


def test_three_seed_v140_gate_rejects_protocol_drift(tmp_path: Path) -> None:
    reports = [report(tmp_path / f"{seed}.json", seed) for seed in (42, 123, 777)]
    reports[2][1]["hyperparameters"]["steps"] = 12000
    reports[2][0].write_text(json.dumps(reports[2][1]), encoding="utf-8")
    output = aggregate(reports)
    assert output["status"] == "fail"
    assert "protocol_identity_drift:seed777" in output["failures"]
