from __future__ import annotations

import copy

from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    v159_user_approved_v140_source_acceptance,
    v169_candidate_only_v140_source_acceptance,
)


def _report() -> dict:
    strict = {
        "passed": True,
        "correct_ground_gain_at_least_3pp_over_primary_controls": True,
        "correct_joint_gain_at_least_3pp_over_primary_controls": True,
        "scene_bootstrap_loss_margin_low_above_zero_primary_controls": True,
        "primary_controls_change_prediction_on_at_least_10pct_states": True,
        "correct_ground_at_least_2x_class_random_expectation": True,
        "ptv3_backbone_zero_exact_zero_every_record": True,
        "ptv3_backbone_zero_exact_type_zero_every_record": True,
        "correct_ground_gain_at_least_3pp_over_ptv3_zero": True,
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle": True,
        "correct_type_gain_at_least_3pp_over_primary_controls": True,
        "correct_type_accuracy_at_least_58pct": True,
    }
    return {
        "schema": "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102",
        "ranker_variant": "v140_geometric_shell_hierarchical",
        "positive_set_objective": "probability_mass",
        "official_hm3d_train_only": True,
        "formal_hm3d_validation_touched": False,
        "mtu3d_loaded_or_trained": False,
        "best_selection": {
            "strict_information_gate": strict,
            "paired_causal_effects": {
                "coordinate_shuffle": {
                    "top1_gain_positive_means_correct_better": 0.04,
                    "joint_accuracy_gain_positive_means_correct_better": 0.03,
                    "prediction_change_rate": 0.60,
                    "loss_margin_positive_means_correct_better": 0.10,
                }
            },
        },
    }


def test_v159_accepts_a_v140_source_that_passed_every_strict_gate() -> None:
    result = v159_user_approved_v140_source_acceptance(_report())
    assert result["strict_information_gate_originally_passed"] is True
    assert result["original_failed_checks"] == []
    assert result["passed"] is True


def test_v159_still_accepts_only_the_declared_historical_exception() -> None:
    report = _report()
    strict = report["best_selection"]["strict_information_gate"]
    strict["passed"] = False
    strict["correct_type_accuracy_at_least_58pct"] = False
    result = v159_user_approved_v140_source_acceptance(report)
    assert result["passed"] is True

    rejected = copy.deepcopy(report)
    rejected["best_selection"]["strict_information_gate"][
        "correct_ground_gain_at_least_3pp_over_primary_controls"
    ] = False
    result = v159_user_approved_v140_source_acceptance(rejected)
    assert result["passed"] is False


def test_v169_candidate_only_acceptance_does_not_require_joint_source_gain() -> None:
    report = _report()
    report["best_selection"]["paired_causal_effects"]["coordinate_shuffle"][
        "joint_accuracy_gain_positive_means_correct_better"
    ] = 0.011624
    inherited = v159_user_approved_v140_source_acceptance(report)
    candidate_only = v169_candidate_only_v140_source_acceptance(report)
    assert inherited["passed"] is False
    assert candidate_only["inherited_coordinate_joint_check"] is False
    assert candidate_only["coordinate_joint_check_used_for_acceptance"] is False
    assert candidate_only["outer_external_fold_read_for_acceptance"] is False
    assert candidate_only["passed"] is True


def test_v169_candidate_only_still_rejects_weak_coordinate_top1() -> None:
    report = _report()
    report["best_selection"]["paired_causal_effects"]["coordinate_shuffle"][
        "top1_gain_positive_means_correct_better"
    ] = 0.02
    result = v169_candidate_only_v140_source_acceptance(report)
    assert result["passed"] is False
