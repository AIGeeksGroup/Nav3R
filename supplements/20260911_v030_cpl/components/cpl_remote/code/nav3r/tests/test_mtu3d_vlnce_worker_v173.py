from __future__ import annotations

import copy
from argparse import Namespace

import pytest

from scripts.mtu3d_objectnav_worker import (
    V173_REPORT_SCHEMA,
    validate_v173_training_report,
)
from scripts.train_vlnce_ptv3_early_token_v173 import (
    validate_architecture_smoke_protocol,
)


def accepted_report() -> dict:
    return {
        "schema": V173_REPORT_SCHEMA,
        "fusion_mode": "vlnce_v173",
        "status": "pass",
        "adapter_checkpoint_sha256": "adapter-sha",
        "seed": 42,
        "official_r2r_train_only": True,
        "scene_disjoint": True,
        "same_shared_task_delta_for_baseline_correct_and_zero": True,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "point_modified_query_read_by_shared_task_adapter": False,
        "conditions_evaluated": ["baseline", "correct", "ptv3_backbone_zero"],
        "frozen_integrity": {
            "mtu3d_state_unchanged": True,
            "shared_task_adapter_state_unchanged": True,
            "trainable_state_changed": True,
            "nonzero_gradient_steps_positive": True,
        },
        "dynamic_early_token_audit": {
            "passed": True,
            "all_three_early_layers_executed_with_local_points": True,
            "ptv3_zero_all_layer_deltas_exact_zero": True,
            "ptv3_zero_query_exact_baseline": True,
            "ptv3_zero_ground_logits_exact_baseline": True,
            "ptv3_zero_decision_logits_exact_baseline": True,
            "post_logit_residual_absent": True,
        },
        "selection": {
            "paired": {
                "online_action_gain": 0.01,
                "online_action_rescue_count": 3,
                "online_action_harm_count": 2,
            }
        },
    }


def test_v173_accepts_positive_r2r_train_only_adapter() -> None:
    accepted = validate_v173_training_report(
        accepted_report(), adapter_sha256="adapter-sha"
    )
    assert accepted["paired_vlnce_pilot_eligible"] is True
    assert accepted["selection_online_action_gain"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda report: report["selection"]["paired"].update(
                online_action_gain=0.0
            ),
            "gain is not positive",
        ),
        (
            lambda report: report.update(formal_validation_touched=True),
            "leakage gates failed",
        ),
        (
            lambda report: report["dynamic_early_token_audit"].update(
                ptv3_zero_query_exact_baseline=False
            ),
            "dynamic invariant failed",
        ),
    ],
)
def test_v173_fails_closed(mutator, match: str) -> None:
    report = copy.deepcopy(accepted_report())
    mutator(report)
    with pytest.raises(RuntimeError, match=match):
        validate_v173_training_report(report, adapter_sha256="adapter-sha")


def test_v173_final_state_is_restricted_to_two_step_architecture_smoke() -> None:
    valid = Namespace(
        architecture_smoke_use_final_state=True,
        steps=2,
        selection_interval=1,
        selection_scene_count=1,
        maximum_decisions_per_scene=2,
    )
    validate_architecture_smoke_protocol(valid)
    invalid = copy.deepcopy(valid)
    invalid.steps = 3
    with pytest.raises(ValueError, match="restricted to architecture smoke"):
        validate_architecture_smoke_protocol(invalid)
