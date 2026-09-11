import json
from pathlib import Path

from scripts.aggregate_objectnav_v152_three_seed_train_gate import (
    EXPECTED_CONDITIONS,
    aggregate,
)


def report(path: Path, seed: int) -> tuple[Path, dict]:
    conditions = {
        name: {
            "mean_loss": 1.0 if name == "correct" else 2.0,
            "ground_accuracy": 0.6 if name == "correct" else 0.5,
            "decision_accuracy": 0.7,
            "joint_accuracy": 0.5 if name == "correct" else 0.4,
            "global_any_positive_ground_accuracy": 0.5,
            "class_restricted_any_positive_ground_accuracy": 0.6,
        }
        for name in EXPECTED_CONDITIONS
    }
    paired = {
        name: {
            "mean_correct_loss_advantage": 1.0,
            "loss_advantage_scene_bootstrap_ci95": {"low": 0.1, "high": 1.5},
            "prediction_change_rate": 0.1,
        }
        for name in ("baseline", *EXPECTED_CONDITIONS[2:])
    }
    payload = {
        "schema": "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152",
        "fusion_mode": "objectnav_v152",
        "seed": seed,
        "status": "pass",
        "teacher_label_sha256": "labels",
        "teacher_label_file_sha256": ["file"],
        "teacher_label_schemas": ["schema"],
        "split_protocol": {"fold_count": 1},
        "training_hyperparameters": {"steps": 1500},
        "predeclared_thresholds": {"margin": 0.01},
        "selection_scenes": ["a", "b"],
        "shared_task_adapter_checkpoint_sha256": "task",
        "shared_task_report_sha256": "task-report",
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "controls_used_for_checkpoint_selection": False,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "best_step": 250,
        "adapter_checkpoint": f"adapter-{seed}",
        "adapter_checkpoint_sha256": f"sha-{seed}",
        "frozen_integrity": {"mtu3d": True, "ranker": True, "bridge": True},
        "overall_gates": {
            "cached_baseline_exact_on_selection": True,
            "frozen_integrity_passed": True,
            "causal_bridge_gate_passed": True,
            "selection_and_external_controls_not_used_for_checkpoint_selection": True,
            "control_protocol_passed": True,
            "external_not_used_for_training_or_checkpoint_selection": True,
        },
        "point_ranker_causal_specificity_gate": {
            "passed": False,
            "remediated_by_v152_train_only_hard_negative_gate": True,
        },
        "final_causal_evaluation": {
            "conditions": conditions,
            "paired_causal_effects": paired,
            "strict_bridge_gate": {"all_controls": True, "passed": True},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


def test_three_seed_gate_passes_only_stable_identical_protocol(tmp_path: Path) -> None:
    reports = [report(tmp_path / f"{seed}.json", seed) for seed in (42, 123, 777)]
    output = aggregate(reports)
    assert output["status"] == "pass"
    assert output["all_three_seed_strict_gates_passed"] is True
    assert output["condition_mean_std"]["correct"]["ground_accuracy"]["mean"] == 0.6
    assert output["paired_effect_mean_std"]["baseline"][
        "each_seed_ci95_low_above_zero"
    ] is True


def test_three_seed_gate_fails_one_bad_seed(tmp_path: Path) -> None:
    reports = [report(tmp_path / f"{seed}.json", seed) for seed in (42, 123, 777)]
    reports[1][1]["status"] = "fail"
    reports[1][0].write_text(json.dumps(reports[1][1]), encoding="utf-8")
    output = aggregate(reports)
    assert output["status"] == "fail"
    assert "seed123:status" in output["failures"]
