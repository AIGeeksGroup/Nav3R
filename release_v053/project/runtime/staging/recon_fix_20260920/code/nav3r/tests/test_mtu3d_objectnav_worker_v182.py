from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.mtu3d_objectnav_worker import (
    build_v182_runtime_system,
    validate_v182_training_report,
)


def _report():
    return {
        "schema": "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182",
        "fusion_mode": "objectnav_v182_gate",
        "status": "phase1_ready",
        "seed": 777,
        "adapter_checkpoint_sha256": "adapter",
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "shared_point_free_task_adapter_used": True,
        "same_shared_task_delta_for_baseline_correct_and_controls": True,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "external_causal_evaluation_deferred": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "point_modified_query_read_by_shared_task_adapter": False,
        "v182_onpolicy_label_acceptance": {
            "passed": True,
            "rollout_policy": "frozen_v175_bounded_source_policy",
            "labels_used_only_after_policy_action": True,
            "checks": {
                "teacher_computed_after_action_and_never_controls_rollout": True,
            },
        },
        "frozen_integrity": {
            "mtu3d": True,
            "ptv3": True,
            "source": True,
            "optimized": True,
        },
        "v182_dynamic_layer34_source_audit": {
            "passed": True,
            "single_insertion_after_layer3_before_layer4": True,
            "frozen_source_raw_query_delta_nonzero": True,
            "trained_public_gate_nonzero": True,
            "coordinate_changes_public_query_or_logits": True,
            "ptv3_zero_public_query_delta_exact_zero": True,
            "ptv3_zero_public_ground_exact_cached_baseline": True,
            "ptv3_zero_public_decision_exact_cached_baseline": True,
        },
        "v182_frozen_source_adapter_sha256": "source",
        "v182_frozen_source_load": {
            "schema": "nav3r-mtu3d-ptv3-layer34-source/v182",
            "complete": True,
        },
    }


def _aggregate():
    return {
        "schema": "nav3r-objectnav-v182-layer34-three-seed-aggregate/v1",
        "passed": True,
        "predeclared_online_seed_selection": {
            "rule": (
                "largest_heldout_train_online_action_gain_then_lower_harm_"
                "then_larger_ground_gain"
            ),
            "formal_hm3d_validation_used": False,
            "selected_seed": 777,
            "selected_adapter_sha256": "adapter",
        },
    }


def test_v182_runtime_accepts_only_selected_frozen_two_phase_adapter():
    result = validate_v182_training_report(
        _report(), adapter_sha256="adapter", aggregate=_aggregate()
    )
    assert result["seed"] == 777
    assert result["single_insertion_after_layer3_before_layer4"] is True
    assert result["ptv3_zero_exact_frozen_baseline"] is True


def test_v182_runtime_constructor_matches_module_contract():
    observed = {}

    class FakeSystem:
        def __init__(self, point_encoder, navigation_model, **kwargs):
            observed.update(kwargs)

        def to(self, device):
            observed["device"] = device
            return self

    system = build_v182_runtime_system(
        FakeSystem, object(), object(), device="cuda:5"
    )
    assert isinstance(system, FakeSystem)
    assert observed == {
        "point_feature_dim": 1088,
        "semantic_feature_dim": 768,
        "lora_rank": 8,
        "quality_rank": 16,
        "quality_hidden_dim": 32,
        "device": "cuda:5",
    }


@pytest.mark.parametrize(
    "mutation",
    ["sha", "coordinate", "ptv3_zero", "source", "selection"],
)
def test_v182_runtime_fails_closed(mutation: str):
    report = deepcopy(_report())
    aggregate = deepcopy(_aggregate())
    adapter_sha = "adapter"
    if mutation == "sha":
        adapter_sha = "wrong"
    elif mutation == "coordinate":
        report["v182_dynamic_layer34_source_audit"][
            "coordinate_changes_public_query_or_logits"
        ] = False
    elif mutation == "ptv3_zero":
        report["v182_dynamic_layer34_source_audit"][
            "ptv3_zero_public_ground_exact_cached_baseline"
        ] = False
    elif mutation == "source":
        report["v182_frozen_source_load"]["complete"] = False
    elif mutation == "selection":
        aggregate["predeclared_online_seed_selection"]["selected_seed"] = 123
    with pytest.raises(RuntimeError):
        validate_v182_training_report(
            report, adapter_sha256=adapter_sha, aggregate=aggregate
        )
