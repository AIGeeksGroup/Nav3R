from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "aggregate_objectnav_v31_token_attention_oof.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_objectnav_v31_oof", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def report(fold: int) -> dict:
    condition = {
        "baseline": (10.0, 0.10, 0.08),
        "correct": (8.0, 0.14, 0.10),
        "candidate_binding_shuffle": (9.0, 0.12, 0.09),
        "wrong_scene_1": (9.0, 0.12, 0.09),
        "wrong_scene_2": (9.0, 0.12, 0.09),
        "wrong_scene_3": (9.0, 0.12, 0.09),
    }
    effects = {}
    for name in ("baseline", *MODULE.CONTROL_NAMES):
        effects[f"correct_vs_{name}"] = {
            "count": 10,
            "loss_margin_positive_means_correct_better": (
                2.0 if name == "baseline" else 1.0
            ),
            "loss_margin_scene_bootstrap_ci95": {
                "low": 0.5,
                "high": 1.5,
                "samples": 5000,
            },
            "ground_accuracy_gain": 0.04 if name == "baseline" else 0.02,
            "joint_accuracy_gain": 0.02 if name == "baseline" else 0.01,
            "ground_prediction_change_rate": 0.1,
        }
    return {
        "schema": "nav3r-online-candidate-local-training/v31",
        "frozen_mtu3d_state_bitwise_unchanged": True,
        "external_metrics_used_for_optimization_or_checkpoint_selection": False,
        "split_audit": {
            "oof_protocol": {"fold_count": 5, "fold_index": fold},
            "external_scenes": [f"scene{fold * 24 + index}" for index in range(24)],
        },
        "external_metrics": {
            "conditions": {
                name: {
                    "sample_count": 10,
                    "mean_loss": values[0],
                    "ground_accuracy": values[1],
                    "decision_accuracy": 0.5,
                    "joint_accuracy": values[2],
                }
                for name, values in condition.items()
            },
            "paired_causal_effects": effects,
            "causal_gate": {
                "strict_point_use_gate": {
                    "no_points_is_exact_baseline": True,
                    "ptv3_backbone_zero_is_exact_baseline": True,
                }
            },
        },
    }


def test_aggregate_requires_and_passes_five_isolated_external_folds() -> None:
    result = MODULE.aggregate_reports([report(fold) for fold in range(5)])
    assert result["external_scene_count"] == 120
    assert result["external_decision_count"] == 50
    assert result["pooled_effects"]["correct_vs_baseline"][
        "ground_accuracy_gain"
    ] == pytest.approx(0.04)
    assert result["predeclared_gate"]["passed"] is True


def test_aggregate_rejects_external_scene_overlap() -> None:
    reports = [report(fold) for fold in range(5)]
    reports[1]["split_audit"]["external_scenes"][0] = reports[0][
        "split_audit"
    ]["external_scenes"][0]
    with pytest.raises(ValueError, match="120 unique scenes"):
        MODULE.aggregate_reports(reports)
