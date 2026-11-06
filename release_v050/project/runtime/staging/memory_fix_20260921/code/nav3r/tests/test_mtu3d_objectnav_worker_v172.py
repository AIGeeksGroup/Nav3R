from __future__ import annotations

import copy

import pytest
import torch

from scripts.mtu3d_objectnav_worker import (
    attach_runtime_online_decision_index,
    reconstruction_quality_snapshot,
    validate_v172_training_report,
    validate_v175_bounded_source_pilot_report,
    validate_v177_bounded_source_capture_report,
)


def _valid_inputs():
    report = {
        "schema": "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172",
        "status": "pass",
        "fusion_mode": "objectnav_v172",
        "seed": 42,
        "adapter_checkpoint_sha256": "adapter-sha",
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "shared_point_free_task_adapter_used": True,
        "same_shared_task_delta_for_baseline_correct_and_controls": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "point_modified_query_read_by_shared_task_adapter": False,
        "v172_onpolicy_label_acceptance": {
            "passed": True,
            "rollout_policy": "frozen_v171_point_policy",
        },
        "v172_cached_baseline_contract": {
            "schema": "nav3r-v172-cached-shared-baseline-contract/v1",
            "cache_logit_source": (
                "frozen_mtu3d_plus_shared_point_free_task_adapter"
            ),
            "raw_mtu3d_compared_directly_to_cache": False,
            "shared_task_reproduction_exact": True,
            "checked_forward_count": 1,
        },
        "frozen_integrity": {
            "mtu3d_state_unchanged": True,
            "point_ranker_state_unchanged_or_absent": True,
            "shared_point_free_task_adapter_state_unchanged": True,
            "v80_frozen_v77_base_state_unchanged_or_absent": True,
            "v100_frozen_v99_scorer_state_unchanged_or_absent": True,
            "v172_frozen_v171_early_token_source_unchanged_or_absent": True,
            "trainable_bridge_state_changed": True,
            "optimizer_steps_positive": True,
            "nonzero_bridge_gradient_steps_positive": True,
        },
        "v172_dynamic_onpolicy_trust_audit": {
            "passed": True,
            "all_three_early_layers_executed_with_local_points": True,
            "correct_decision_logits_exact_cached_baseline_or_not_applicable": True,
            "ptv3_zero_ground_logits_exact_cached_baseline": True,
            "ptv3_zero_decision_logits_exact_cached_baseline": True,
        },
    }
    aggregate = {
        "schema": "nav3r-objectnav-v172-onpolicy-trust-three-seed-aggregate/v1",
        "passed": True,
        "predeclared_online_seed_selection": {
            "rule": "largest_scene_disjoint_onpolicy_online_action_gain",
            "formal_hm3d_validation_used": False,
            "selected_seed": 42,
            "selected_adapter_sha256": "adapter-sha",
        },
    }
    return report, aggregate


def test_v172_runtime_accepts_selected_onpolicy_trust_seed():
    report, aggregate = _valid_inputs()
    result = validate_v172_training_report(
        report, adapter_sha256="adapter-sha", aggregate=aggregate
    )
    assert result["onpolicy_train_only"] is True
    assert result["decision_logits_exact_frozen_baseline"] is True


@pytest.mark.parametrize(
    "mutation",
    ["adapter", "aggregate", "seed", "rollout", "cache", "frozen", "formal"],
)
def test_v172_runtime_fails_closed(mutation: str):
    report, aggregate = _valid_inputs()
    adapter = "adapter-sha"
    if mutation == "adapter":
        adapter = "wrong"
    elif mutation == "aggregate":
        aggregate["passed"] = False
    elif mutation == "seed":
        aggregate["predeclared_online_seed_selection"]["selected_seed"] = 777
    elif mutation == "rollout":
        report["v172_onpolicy_label_acceptance"]["rollout_policy"] = "baseline"
    elif mutation == "cache":
        report["v172_cached_baseline_contract"]["checked_forward_count"] = 0
    elif mutation == "frozen":
        report["frozen_integrity"]["v172_frozen_v171_early_token_source_unchanged_or_absent"] = False
    elif mutation == "formal":
        report["formal_hm3d_validation_touched"] = True
    with pytest.raises(RuntimeError):
        validate_v172_training_report(
            copy.deepcopy(report),
            adapter_sha256=adapter,
            aggregate=copy.deepcopy(aggregate),
        )


def test_v175_bounded_source_pilot_requires_positive_train_heldout_panel():
    report, _ = _valid_inputs()
    report.update(
        {
            "status": "phase1_ready",
            "architecture_smoke_use_final_state": True,
            "optimizer_steps": 2,
            "formal_hm3d_validation_touched": False,
            "formal_validation_touched": False,
            "v172_always_open_bounded_source_selection": {
                "sample_count": 602,
                "scene_count": 29,
                "baseline_online_action_accuracy": 127 / 602,
                "online_action_accuracy": 129 / 602,
                "online_action_rescue_count": 16,
                "online_action_harm_count": 14,
                "decision_logits_exact_baseline_every_record": True,
            },
        }
    )
    acceptance = validate_v175_bounded_source_pilot_report(
        report, adapter_sha256="adapter-sha"
    )
    assert acceptance["learned_trust_parameters_used"] is False
    assert acceptance["heldout_train_online_action_gain"] > 0
    failed = copy.deepcopy(report)
    failed["v172_always_open_bounded_source_selection"][
        "online_action_harm_count"
    ] = 16
    with pytest.raises(RuntimeError, match="positive heldout-train"):
        validate_v175_bounded_source_pilot_report(
            failed, adapter_sha256="adapter-sha"
        )


def test_v177_capture_reuses_exact_bounded_source_but_changes_only_role():
    report, _ = _valid_inputs()
    report.update(
        {
            "status": "phase1_ready",
            "architecture_smoke_use_final_state": True,
            "optimizer_steps": 2,
            "adapter_checkpoint_sha256": "adapter-sha",
            "v172_always_open_bounded_source_selection": {
                "sample_count": 602,
                "scene_count": 29,
                "baseline_online_action_accuracy": 0.21096345514950166,
                "online_action_accuracy": 0.21428571428571427,
                "online_action_rescue_count": 16,
                "online_action_harm_count": 14,
                "decision_logits_exact_baseline_every_record": True,
            },
        }
    )
    acceptance = validate_v177_bounded_source_capture_report(
        report, adapter_sha256="adapter-sha"
    )
    assert acceptance["rollout_policy"] == "frozen_v175_bounded_source_policy"
    assert acceptance["learned_trust_parameters_used"] is False
    assert acceptance["formal_hm3d_validation_touched"] is False


def test_v177_reconstruction_quality_snapshot_is_deployment_only_and_consistent():
    result = reconstruction_quality_snapshot(
        last_attempt={
            "zplusm_update_accepted": False,
            "metric_depth_error_median_m": 0.04,
            "candidate_ptv3_trusted_voxels": 91,
            "unexpected_tensor": torch.ones(2),
        },
        last_accepted={
            "zplusm_update_accepted": True,
            "metric_depth_error_median_m": 0.02,
            "metric_depth_error_p90_m": 0.07,
            "ptv3_trusted_voxels": 512,
        },
        attempted_updates=10,
        accepted_updates=8,
        rejected_updates=2,
    )
    assert result["acceptance_rate"] == 0.8
    assert result["last_attempt"]["zplusm_update_accepted"] is False
    assert result["last_accepted"]["zplusm_update_accepted"] is True
    assert "unexpected_tensor" not in result["last_attempt"]
    assert result["goal_coordinates_used"] is False
    with pytest.raises(ValueError, match="inconsistent"):
        reconstruction_quality_snapshot(
            last_attempt=None,
            last_accepted=None,
            attempted_updates=2,
            accepted_updates=2,
            rejected_updates=1,
        )


@pytest.mark.parametrize("kind", ["candidate_local_v166", "candidate_local_v172"])
def test_online_adapters_receive_current_runtime_decision_index(kind: str):
    batch = {}
    attach_runtime_online_decision_index(
        batch,
        adapter_kind=kind,
        current_decision_index=7,
        device=torch.device("cpu"),
    )
    assert torch.equal(batch["nav3r_decision_index"], torch.tensor([7]))


def test_runtime_decision_index_is_scoped_and_fails_closed():
    batch = {}
    attach_runtime_online_decision_index(
        batch,
        adapter_kind="candidate_local_v171",
        current_decision_index=-1,
        device=torch.device("cpu"),
    )
    assert "nav3r_decision_index" not in batch
    with pytest.raises(RuntimeError, match="candidate_local_v172"):
        attach_runtime_online_decision_index(
            batch,
            adapter_kind="candidate_local_v172",
            current_decision_index=-1,
            device=torch.device("cpu"),
        )
