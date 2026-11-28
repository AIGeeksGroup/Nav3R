#!/usr/bin/env python3
"""Persistent MTU3D/Nav3R inference worker for the HM3D ObjectNav A/B test.

The worker owns all large models on one GPU.  It accepts RGB-D observation
windows through remote-local NPZ files, builds online MTU3D candidates, and
returns a model-selected object/frontier waypoint.  Goal coordinates are not
part of its request schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import replace
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
from typing import Any, Mapping

import cv2
import numpy as np
import torch


V173_ADAPTER_SCHEMA = "nav3r-mtu3d-ptv3-instruction-early-token-adapter/v173"
V173_REPORT_SCHEMA = "nav3r-mtu3d-ptv3-instruction-early-token-training/v173"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deployment_fusion_gate_acceptance(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate either the original gate or the explicit calibration-only exception."""

    gate = payload.get("selection_gate") or {}
    failures = sorted(
        key for key, value in gate.items() if key != "passed" and value is not True
    )
    if gate.get("passed") is True and not failures:
        return {"mode": "predeclared_fusion_gate_pass", "override": False}
    acceptance = payload.get("fusion_selection_acceptance") or {}
    allowed_failures = [
        "correct_loss_advantage_ci_low_above_zero_primary_controls",
        "correct_loss_below_frozen_mtu3d_baseline",
    ]
    if not (
        gate.get("passed") is False
        and failures == allowed_failures
        and acceptance.get("mode")
        == "explicit_user_approved_probability_loss_family_shortfall"
        and acceptance.get("original_gate_passed") is False
        and sorted(acceptance.get("original_gate_failures") or [])
        == allowed_failures
        and acceptance.get("user_approved_override") is True
        and float(acceptance.get("observed_joint_accuracy_gain", -1.0)) >= 0.01
        and float(acceptance.get("observed_ground_accuracy_gain", -1.0)) >= -0.005
        and acceptance.get("probability_calibration_claim_eligible") is False
        and acceptance.get("formal_navigation_evaluation_eligible") is True
        and payload.get("formal_navigation_evaluation_eligible") is True
        and payload.get("full_predeclared_causal_claim_eligible") is False
    ):
        raise RuntimeError("deployment failed its frozen fusion gate")
    return {
        "mode": "explicit_user_approved_probability_loss_family_shortfall",
        "override": True,
        "original_gate_failures": allowed_failures,
    }


def validate_v173_training_report(
    report: Mapping[str, Any], *, adapter_sha256: str
) -> dict[str, Any]:
    """Admit only an R2R-train-only, positive, zero-exact v173 pilot."""

    if report.get("schema") != V173_REPORT_SCHEMA:
        raise RuntimeError("v173 training-report schema mismatch")
    if report.get("fusion_mode") != "vlnce_v173":
        raise RuntimeError("v173 training-report fusion mode drifted")
    if report.get("status") != "pass":
        raise RuntimeError("v173 training safety audit did not pass")
    if not adapter_sha256 or report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v173 adapter/report checkpoint identity mismatch")
    required_true = {
        "official_r2r_train_only": report.get("official_r2r_train_only"),
        "scene_disjoint": report.get("scene_disjoint"),
        "same_shared_task_delta": report.get(
            "same_shared_task_delta_for_baseline_correct_and_zero"
        ),
    }
    failures = sorted(key for key, value in required_true.items() if value is not True)
    if failures:
        raise RuntimeError(f"v173 protocol gates failed: {failures}")
    required_false = {
        "formal_validation_touched": report.get("formal_validation_touched"),
        "controls_used_for_training": report.get("controls_used_for_training"),
        "controls_used_for_checkpoint_selection": report.get(
            "controls_used_for_checkpoint_selection"
        ),
        "point_modified_query_read_by_shared_task_adapter": report.get(
            "point_modified_query_read_by_shared_task_adapter"
        ),
    }
    failures = sorted(key for key, value in required_false.items() if value is not False)
    if failures:
        raise RuntimeError(f"v173 leakage gates failed: {failures}")
    if report.get("conditions_evaluated") != [
        "baseline", "correct", "ptv3_backbone_zero"
    ]:
        raise RuntimeError("v173 causal safety panel drifted")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v173 frozen-integrity audit failed")
    dynamic = report.get("dynamic_early_token_audit") or {}
    if dynamic.get("passed") is not True:
        raise RuntimeError("v173 dynamic early-token audit failed")
    for key in (
        "all_three_early_layers_executed_with_local_points",
        "ptv3_zero_all_layer_deltas_exact_zero",
        "ptv3_zero_query_exact_baseline",
        "ptv3_zero_ground_logits_exact_baseline",
        "ptv3_zero_decision_logits_exact_baseline",
        "post_logit_residual_absent",
    ):
        if dynamic.get(key) is not True:
            raise RuntimeError(f"v173 dynamic invariant failed: {key}")
    selection = report.get("selection") or {}
    paired = selection.get("paired") or {}
    gain = paired.get("online_action_gain")
    if gain is None or float(gain) <= 0.0:
        raise RuntimeError("v173 selection online-action gain is not positive")
    if int(paired.get("online_action_rescue_count", 0)) <= int(
        paired.get("online_action_harm_count", 0)
    ):
        raise RuntimeError("v173 selection rescue does not exceed harm")
    return {
        "schema": "nav3r-v173-runtime-acceptance/v1",
        "training_report_schema": V173_REPORT_SCHEMA,
        "adapter_sha256": adapter_sha256,
        "seed": int(report.get("seed", -1)),
        "selection_online_action_gain": float(gain),
        "r2r_train_only": True,
        "formal_validation_touched": False,
        "paired_vlnce_pilot_eligible": True,
        "full_causal_specificity_claim_eligible": False,
    }


def validate_v152_training_report(
    report: Mapping[str, Any], *, adapter_sha256: str
) -> dict[str, Any]:
    """Fail closed unless a v152 adapter passed its train-heldout causal gate.

    The adapter checkpoint produced by the already-running v152 trainer does
    not embed the final report.  Runtime therefore requires the immutable
    report alongside it and checks the adapter hash, data role, frozen-state
    invariants, and every predeclared causal gate before any navigation model
    is loaded.
    """

    expected_schema = (
        "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
    )
    if report.get("schema") != expected_schema:
        raise RuntimeError("v152 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v152":
        raise RuntimeError("v152 training-report fusion mode drifted")
    if report.get("status") != "pass":
        raise RuntimeError("v152 adapter did not pass its held-out causal gate")
    if not adapter_sha256 or report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v152 adapter/report checkpoint identity mismatch")
    required_true = {
        "official_hm3d_train_only": report.get("official_hm3d_train_only"),
        "official_train_split_only": report.get("official_train_split_only"),
        "controls_evaluated": report.get("controls_evaluated"),
        "controls_evaluated_only_after_checkpoint_freeze": report.get(
            "controls_evaluated_only_after_checkpoint_freeze"
        ),
        "shared_point_free_task_adapter_used": report.get(
            "shared_point_free_task_adapter_used"
        ),
        "same_shared_task_delta_for_baseline_correct_and_controls": report.get(
            "same_shared_task_delta_for_baseline_correct_and_controls"
        ),
    }
    failures = sorted(key for key, value in required_true.items() if value is not True)
    if failures:
        raise RuntimeError(f"v152 deployment protocol gates failed: {failures}")
    required_false = {
        "formal_hm3d_validation_touched": report.get(
            "formal_hm3d_validation_touched"
        ),
        "formal_validation_touched": report.get("formal_validation_touched"),
        "controls_used_for_checkpoint_selection": report.get(
            "controls_used_for_checkpoint_selection"
        ),
        "external_used_for_training_or_checkpoint_selection": report.get(
            "external_used_for_training_or_checkpoint_selection"
        ),
        "point_modified_query_read_by_shared_task_adapter": report.get(
            "point_modified_query_read_by_shared_task_adapter"
        ),
    }
    failures = sorted(key for key, value in required_false.items() if value is not False)
    if failures:
        raise RuntimeError(f"v152 deployment leakage gates failed: {failures}")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v152 frozen-integrity audit did not fully pass")
    overall = report.get("overall_gates") or {}
    for key in (
        "cached_baseline_exact_on_selection",
        "frozen_integrity_passed",
        "causal_bridge_gate_passed",
        "selection_and_external_controls_not_used_for_checkpoint_selection",
        "control_protocol_passed",
        "external_not_used_for_training_or_checkpoint_selection",
    ):
        if overall.get(key) is not True:
            raise RuntimeError(f"v152 overall deployment gate failed: {key}")
    strict = (report.get("final_causal_evaluation") or {}).get(
        "strict_bridge_gate"
    ) or {}
    if strict.get("passed") is not True or any(
        value is not True for key, value in strict.items() if key != "passed"
    ):
        raise RuntimeError("v152 final held-out causal gate is incomplete")
    source = report.get("point_ranker_causal_specificity_gate") or {}
    if not (
        source.get("passed") is True
        or source.get("remediated_by_v152_train_only_hard_negative_gate") is True
    ):
        raise RuntimeError("v152 source specificity was neither passed nor remediated")
    return {
        "schema": "nav3r-v152-runtime-acceptance/v1",
        "training_report_schema": expected_schema,
        "adapter_sha256": adapter_sha256,
        "heldout_causal_gate_passed": True,
        "formal_hm3d_validation_touched": False,
    }


def validate_v166_training_report(
    report: Mapping[str, Any], *, adapter_sha256: str
) -> dict[str, Any]:
    """Fail closed for an explicitly exploratory fold-specific v166 rollout.

    V166 did not clear the preregistered +1pp aggregate efficacy threshold, so
    this acceptance must never be confused with permission for HM3D dev or a
    formal navigation claim.  It only establishes that one immutable adapter
    is a leakage-free external-fold model whose frozen/counterfactual checks
    passed and can therefore be used on scenes listed in ``external_scenes``.
    The launcher separately proves that every selected rollout scene belongs
    to that list.
    """

    expected_schema = (
        "nav3r-mtu3d-ptv3-joint-action-cross-attention-training/v166"
    )
    if report.get("schema") != expected_schema:
        raise RuntimeError("v166 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v166":
        raise RuntimeError("v166 training-report fusion mode drifted")
    if report.get("status") != "pass":
        raise RuntimeError("v166 fold adapter did not pass its external-fold checks")
    if not adapter_sha256 or report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v166 adapter/report checkpoint identity mismatch")
    required_true = {
        "official_hm3d_train_only": report.get("official_hm3d_train_only"),
        "official_train_split_only": report.get("official_train_split_only"),
        "controls_evaluated": report.get("controls_evaluated"),
        "controls_evaluated_only_after_checkpoint_freeze": report.get(
            "controls_evaluated_only_after_checkpoint_freeze"
        ),
        "shared_point_free_task_adapter_used": report.get(
            "shared_point_free_task_adapter_used"
        ),
        "same_shared_task_delta_for_baseline_correct_and_controls": report.get(
            "same_shared_task_delta_for_baseline_correct_and_controls"
        ),
    }
    failures = sorted(key for key, value in required_true.items() if value is not True)
    if failures:
        raise RuntimeError(f"v166 exploratory protocol gates failed: {failures}")
    required_false = {
        "formal_hm3d_validation_touched": report.get(
            "formal_hm3d_validation_touched"
        ),
        "formal_validation_touched": report.get("formal_validation_touched"),
        "controls_used_for_checkpoint_selection": report.get(
            "controls_used_for_checkpoint_selection"
        ),
        "external_used_for_training_or_checkpoint_selection": report.get(
            "external_used_for_training_or_checkpoint_selection"
        ),
        "point_modified_query_read_by_shared_task_adapter": report.get(
            "point_modified_query_read_by_shared_task_adapter"
        ),
    }
    failures = sorted(key for key, value in required_false.items() if value is not False)
    if failures:
        raise RuntimeError(f"v166 exploratory leakage gates failed: {failures}")
    external_scenes = sorted(str(value) for value in report.get("external_scenes") or [])
    if not external_scenes:
        raise RuntimeError("v166 exploratory adapter has no declared external scenes")
    split = report.get("split_protocol") or {}
    if int(split.get("fold_count", -1)) != 5 or int(split.get("external_fold", -1)) < 0:
        raise RuntimeError("v166 external-fold protocol is incomplete")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v166 frozen-integrity audit did not fully pass")
    overall = report.get("overall_gates") or {}
    for key in (
        "cached_baseline_exact_on_selection",
        "frozen_integrity_passed",
        "causal_bridge_gate_passed",
        "selection_and_external_controls_not_used_for_checkpoint_selection",
        "control_protocol_passed",
        "external_not_used_for_training_or_checkpoint_selection",
        "v166_dynamic_score_audit_passed_or_not_applicable",
    ):
        if overall.get(key) is not True:
            raise RuntimeError(f"v166 overall exploratory gate failed: {key}")
    strict = (report.get("final_causal_evaluation") or {}).get(
        "strict_bridge_gate"
    ) or {}
    if strict.get("passed") is not True or any(
        value is not True for key, value in strict.items() if key != "passed"
    ):
        raise RuntimeError("v166 external-fold strict gate is incomplete")
    return {
        "schema": "nav3r-v166-exploratory-runtime-acceptance/v1",
        "training_report_schema": expected_schema,
        "adapter_sha256": adapter_sha256,
        "external_fold": int(split["external_fold"]),
        "external_scene_count": len(external_scenes),
        "external_scenes_sha256": hashlib.sha256(
            ("\n".join(external_scenes) + "\n").encode("utf-8")
        ).hexdigest(),
        "heldout_fold_checks_passed": True,
        "formal_hm3d_validation_touched": False,
        "formal_efficacy_claim_eligible": False,
        "exploratory_closed_loop_only": True,
    }


def validate_v170_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed for the preregistered three-seed v170 online pilot.

    V170 intentionally uses a moderate aggregate efficacy gate: a small,
    reproducible correct-cloud gain is sufficient to start paired ObjectNav,
    while coordinate/wrong-scene controls remain deferred.  Runtime admission
    therefore binds one immutable seed adapter to both its completed safety
    report and the immutable three-seed aggregate; it never reinterprets a
    single-seed result as efficacy evidence.
    """

    expected_schema = "nav3r-mtu3d-ptv3-early-token-srt-training/v170"
    if report.get("schema") != expected_schema:
        raise RuntimeError("v170 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v170":
        raise RuntimeError("v170 training-report fusion mode drifted")
    if report.get("status") != "pass":
        raise RuntimeError("v170 seed adapter did not complete its safety panel")
    if not adapter_sha256 or report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v170 adapter/report checkpoint identity mismatch")

    required_true = {
        "official_hm3d_train_only": report.get("official_hm3d_train_only"),
        "official_train_split_only": report.get("official_train_split_only"),
        "controls_evaluated": report.get("controls_evaluated"),
        "controls_evaluated_only_after_checkpoint_freeze": report.get(
            "controls_evaluated_only_after_checkpoint_freeze"
        ),
        "shared_point_free_task_adapter_used": report.get(
            "shared_point_free_task_adapter_used"
        ),
        "same_shared_task_delta_for_baseline_correct_and_controls": report.get(
            "same_shared_task_delta_for_baseline_correct_and_controls"
        ),
    }
    failures = sorted(key for key, value in required_true.items() if value is not True)
    if failures:
        raise RuntimeError(f"v170 deployment protocol gates failed: {failures}")
    required_false = {
        "formal_hm3d_validation_touched": report.get(
            "formal_hm3d_validation_touched"
        ),
        "formal_validation_touched": report.get("formal_validation_touched"),
        "controls_used_for_training": report.get("controls_used_for_training"),
        "controls_used_for_checkpoint_selection": report.get(
            "controls_used_for_checkpoint_selection"
        ),
        "external_used_for_training_or_checkpoint_selection": report.get(
            "external_used_for_training_or_checkpoint_selection"
        ),
        "point_modified_query_read_by_shared_task_adapter": report.get(
            "point_modified_query_read_by_shared_task_adapter"
        ),
    }
    failures = sorted(key for key, value in required_false.items() if value is not False)
    if failures:
        raise RuntimeError(f"v170 deployment leakage gates failed: {failures}")

    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v170 frozen-integrity audit did not fully pass")
    overall = report.get("overall_gates") or {}
    for key in (
        "cached_baseline_exact_on_selection",
        "frozen_integrity_passed",
        "causal_bridge_gate_passed",
        "controls_not_used_for_training_or_checkpoint_selection",
        "selection_and_external_controls_not_used_for_checkpoint_selection",
        "control_protocol_passed",
        "external_not_used_for_training_or_checkpoint_selection",
        "v170_dynamic_early_token_audit_passed_or_not_applicable",
    ):
        if overall.get(key) is not True:
            raise RuntimeError(f"v170 overall deployment gate failed: {key}")

    causal = report.get("final_causal_evaluation") or {}
    if tuple(causal.get("conditions_evaluated") or ()) != (
        "baseline",
        "correct",
        "ptv3_backbone_zero",
    ):
        raise RuntimeError("v170 fast causal panel conditions drifted")
    strict = causal.get("strict_bridge_gate") or {}
    if strict.get("passed") is not True or any(
        value is not True for key, value in strict.items() if key != "passed"
    ):
        raise RuntimeError("v170 seed safety gate is incomplete")
    dynamic = report.get("v170_dynamic_early_token_audit") or {}
    if dynamic.get("passed") is not True:
        raise RuntimeError("v170 dynamic early-token audit did not pass")
    if not (
        dynamic.get("all_three_early_layers_executed_with_local_points") is True
        and dynamic.get("ptv3_zero_query_delta_exact_zero") is True
        and dynamic.get("ptv3_zero_all_layer_deltas_exact_zero") is True
        and dynamic.get("ptv3_zero_ground_logits_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_decision_logits_exact_cached_baseline") is True
        and dynamic.get("post_logit_residual_absent") is True
        and dynamic.get("online_reconstruction_quality_snapshot_consumed") is True
        and dynamic.get("all_three_quality_gates_audited") is True
        and dynamic.get(
            "correct_raw_bypasses_only_quality_gate_all_layers"
        ) is True
        and dynamic.get(
            "correct_quality_probabilities_finite_and_bounded"
        ) is True
        and dynamic.get("ptv3_zero_quality_gates_closed_all_layers") is True
    ):
        raise RuntimeError("v170 dynamic early-token invariants are incomplete")

    aggregate_schema = "nav3r-objectnav-v170-fast-three-seed-aggregate/v1"
    if aggregate.get("schema") != aggregate_schema or aggregate.get("passed") is not True:
        raise RuntimeError("v170 three-seed aggregate did not pass")
    checks = aggregate.get("checks") or {}
    expected_checks = {
        "mean_online_action_gain_positive",
        "at_least_two_of_three_seeds_positive",
        "no_seed_below_baseline_by_more_than_half_pp",
        "ptv3_zero_exact_baseline_all_seeds",
        "frozen_integrity_all_seeds",
        "dynamic_early_token_audit_all_seeds",
    }
    if set(checks) != expected_checks or any(checks[key] is not True for key in checks):
        raise RuntimeError("v170 aggregate checks are incomplete or drifted")
    seed = str(int(report.get("seed", -1)))
    aggregate_seed = (aggregate.get("seed_results") or {}).get(seed)
    if aggregate_seed is None:
        raise RuntimeError("v170 seed report is absent from the accepted aggregate")
    summaries = causal.get("conditions") or {}
    baseline = summaries.get("baseline") or {}
    correct = summaries.get("correct") or {}
    zero = summaries.get("ptv3_backbone_zero") or {}
    strict_zero_exact = strict.get(
        "ptv3_zero_exact_cached_baseline_every_record"
    )
    expected_seed_metrics = {
        "baseline_online_action_accuracy": baseline.get("online_action_accuracy"),
        "correct_online_action_accuracy": correct.get("online_action_accuracy"),
        "online_action_gain": (
            None
            if baseline.get("online_action_accuracy") is None
            or correct.get("online_action_accuracy") is None
            else correct["online_action_accuracy"] - baseline["online_action_accuracy"]
        ),
        "ground_gain": (
            None
            if baseline.get("ground_accuracy") is None
            or correct.get("ground_accuracy") is None
            else correct["ground_accuracy"] - baseline["ground_accuracy"]
        ),
        "joint_gain": (
            None
            if baseline.get("joint_accuracy") is None
            or correct.get("joint_accuracy") is None
            else correct["joint_accuracy"] - baseline["joint_accuracy"]
        ),
        "executable_ground_gain": (
            None
            if baseline.get("executable_ground_accuracy") is None
            or correct.get("executable_ground_accuracy") is None
            else correct["executable_ground_accuracy"]
            - baseline["executable_ground_accuracy"]
        ),
        "online_action_rescue": correct.get("online_action_rescue_count"),
        "online_action_harm": correct.get("online_action_harm_count"),
        "ptv3_zero_ground_exact": strict_zero_exact,
        "ptv3_zero_decision_exact": (
            strict_zero_exact
            and zero.get("decision_logits_exact_baseline_every_record") is True
        ),
        "frozen_integrity": frozen,
        "dynamic_early_token_audit": dynamic,
    }
    if aggregate_seed != expected_seed_metrics:
        raise RuntimeError("v170 seed report/aggregate metric identity mismatch")
    return {
        "schema": "nav3r-v170-fast-runtime-acceptance/v1",
        "training_report_schema": expected_schema,
        "aggregate_schema": aggregate_schema,
        "adapter_sha256": adapter_sha256,
        "seed": int(seed),
        "three_seed_fast_gate_passed": True,
        "formal_hm3d_validation_touched": False,
        "paired_objectnav_pilot_eligible": True,
        "full_causal_specificity_claim_eligible": False,
        "deferred_controls": ["coordinate", "wrong_scene"],
    }


def validate_v171_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit only the preregistered best held-out-train v171 seed online."""

    expected_schema = "nav3r-mtu3d-ptv3-early-token-ground-training/v171"
    if report.get("schema") != expected_schema:
        raise RuntimeError("v171 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v171":
        raise RuntimeError("v171 training-report fusion mode drifted")
    if report.get("status") != "pass":
        raise RuntimeError("selected v171 seed did not complete its safety panel")
    if report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v171 adapter/report checkpoint identity mismatch")
    for key in (
        "official_hm3d_train_only",
        "official_train_split_only",
        "controls_evaluated",
        "controls_evaluated_only_after_checkpoint_freeze",
        "shared_point_free_task_adapter_used",
        "same_shared_task_delta_for_baseline_correct_and_controls",
    ):
        if report.get(key) is not True:
            raise RuntimeError(f"v171 required protocol flag failed: {key}")
    for key in (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "controls_used_for_training",
        "controls_used_for_checkpoint_selection",
        "external_used_for_training_or_checkpoint_selection",
        "point_modified_query_read_by_shared_task_adapter",
    ):
        if report.get(key) is not False:
            raise RuntimeError(f"v171 leakage flag failed: {key}")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("selected v171 seed frozen/optimization audit failed")
    overall = report.get("overall_gates") or {}
    for key in (
        "cached_baseline_exact_on_selection",
        "frozen_integrity_passed",
        "causal_bridge_gate_passed",
        "controls_not_used_for_training_or_checkpoint_selection",
        "selection_and_external_controls_not_used_for_checkpoint_selection",
        "control_protocol_passed",
        "external_not_used_for_training_or_checkpoint_selection",
        "v171_dynamic_early_token_audit_passed_or_not_applicable",
    ):
        if overall.get(key) is not True:
            raise RuntimeError(f"v171 overall deployment gate failed: {key}")
    causal = report.get("final_causal_evaluation") or {}
    if tuple(causal.get("conditions_evaluated") or ()) != (
        "baseline", "correct", "ptv3_backbone_zero"
    ):
        raise RuntimeError("v171 fast causal panel conditions drifted")
    strict = causal.get("strict_bridge_gate") or {}
    if strict.get("passed") is not True:
        raise RuntimeError("selected v171 seed safety gate failed")
    dynamic = report.get("v171_dynamic_early_token_audit") or {}
    if not (
        dynamic.get("passed") is True
        and dynamic.get("all_three_early_layers_executed_with_local_points") is True
        and dynamic.get("correct_decision_logits_exact_cached_baseline_or_not_applicable")
        is True
        and dynamic.get("ptv3_zero_query_delta_exact_zero") is True
        and dynamic.get("ptv3_zero_all_layer_deltas_exact_zero") is True
        and dynamic.get("ptv3_zero_ground_logits_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_decision_logits_exact_cached_baseline") is True
        and dynamic.get("post_logit_residual_absent") is True
    ):
        raise RuntimeError("v171 dynamic ground-only invariants are incomplete")

    if aggregate.get("schema") != (
        "nav3r-objectnav-v171-fast-three-seed-aggregate/v1"
    ) or aggregate.get("passed") is not True:
        raise RuntimeError("v171 three-seed moderate aggregate did not pass")
    expected_checks = {
        "mean_online_action_gain_positive",
        "at_least_one_seed_positive",
        "at_least_two_of_three_seeds_nonnegative",
        "no_seed_below_baseline_by_more_than_half_pp",
        "correct_decision_exact_baseline_all_seeds",
        "ptv3_zero_exact_baseline_all_seeds",
        "frozen_base_and_optimization_valid_all_seeds",
        "dynamic_early_token_audit_all_seeds",
    }
    checks = aggregate.get("checks") or {}
    if set(checks) != expected_checks or any(value is not True for value in checks.values()):
        raise RuntimeError("v171 aggregate checks are incomplete or drifted")
    selection = aggregate.get("predeclared_online_seed_selection") or {}
    seed = int(report.get("seed", -1))
    if not (
        selection.get("rule") == "largest_official_heldout_train_online_action_gain"
        and selection.get("formal_hm3d_validation_used") is False
        and int(selection.get("selected_seed", -1)) == seed
    ):
        raise RuntimeError("v171 online adapter is not the preregistered selected seed")
    aggregate_seed = (aggregate.get("seed_results") or {}).get(str(seed)) or {}
    summaries = causal.get("conditions") or {}
    baseline = summaries.get("baseline") or {}
    correct = summaries.get("correct") or {}
    gain = correct.get("online_action_accuracy") - baseline.get(
        "online_action_accuracy"
    )
    if not (
        aggregate_seed.get("baseline_online_action_accuracy")
        == baseline.get("online_action_accuracy")
        and aggregate_seed.get("correct_online_action_accuracy")
        == correct.get("online_action_accuracy")
        and aggregate_seed.get("online_action_gain") == gain
        and aggregate_seed.get("correct_decision_exact_baseline") is True
    ):
        raise RuntimeError("v171 selected seed report/aggregate identity mismatch")
    return {
        "schema": "nav3r-v171-fast-runtime-acceptance/v1",
        "training_report_schema": expected_schema,
        "aggregate_schema": aggregate["schema"],
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "heldout_train_online_action_gain": gain,
        "decision_logits_exact_frozen_baseline": True,
        "paired_objectnav_baseline_correct_eligible": True,
        "deferred_controls": ["coordinate", "wrong_scene"],
    }


def validate_v172_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit a selected train-only on-policy trust adapter for online use."""

    if report.get("schema") != "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172":
        raise RuntimeError("v172 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v172" or report.get("status") != "pass":
        raise RuntimeError("v172 training report did not complete its safety panel")
    if report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v172 adapter/report checkpoint identity mismatch")
    for key in (
        "official_hm3d_train_only",
        "official_train_split_only",
        "shared_point_free_task_adapter_used",
        "same_shared_task_delta_for_baseline_correct_and_controls",
    ):
        if report.get(key) is not True:
            raise RuntimeError(f"v172 required protocol flag failed: {key}")
    for key in (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "controls_used_for_training",
        "controls_used_for_checkpoint_selection",
        "external_used_for_training_or_checkpoint_selection",
        "point_modified_query_read_by_shared_task_adapter",
    ):
        if report.get(key) is not False:
            raise RuntimeError(f"v172 leakage flag failed: {key}")
    labels = report.get("v172_onpolicy_label_acceptance") or {}
    if labels.get("passed") is not True or labels.get("rollout_policy") != (
        "frozen_v171_point_policy"
    ):
        raise RuntimeError("v172 on-policy label provenance is incomplete")
    cached_baseline = report.get("v172_cached_baseline_contract") or {}
    if not (
        cached_baseline.get("schema")
        == "nav3r-v172-cached-shared-baseline-contract/v1"
        and cached_baseline.get("cache_logit_source")
        == "frozen_mtu3d_plus_shared_point_free_task_adapter"
        and cached_baseline.get("raw_mtu3d_compared_directly_to_cache") is False
        and cached_baseline.get("shared_task_reproduction_exact") is True
        and int(cached_baseline.get("checked_forward_count", 0)) > 0
    ):
        raise RuntimeError("v172 cached shared-baseline contract is incomplete")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v172 frozen/optimization integrity failed")
    dynamic = report.get("v172_dynamic_onpolicy_trust_audit") or {}
    if not (
        dynamic.get("passed") is True
        and dynamic.get("all_three_early_layers_executed_with_local_points") is True
        and dynamic.get("correct_decision_logits_exact_cached_baseline_or_not_applicable")
        is True
        and dynamic.get("ptv3_zero_ground_logits_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_decision_logits_exact_cached_baseline") is True
    ):
        raise RuntimeError("v172 dynamic trust audit is incomplete")
    if aggregate.get("schema") != (
        "nav3r-objectnav-v172-onpolicy-trust-three-seed-aggregate/v1"
    ) or aggregate.get("passed") is not True:
        raise RuntimeError("v172 moderate three-seed aggregate did not pass")
    selection = aggregate.get("predeclared_online_seed_selection") or {}
    seed = int(report.get("seed", -1))
    if not (
        selection.get("rule")
        == "largest_scene_disjoint_onpolicy_online_action_gain"
        and selection.get("formal_hm3d_validation_used") is False
        and int(selection.get("selected_seed", -1)) == seed
        and selection.get("selected_adapter_sha256") == adapter_sha256
    ):
        raise RuntimeError("v172 adapter is not the preregistered selected seed")
    return {
        "schema": "nav3r-v172-onpolicy-trust-runtime-acceptance/v1",
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "onpolicy_train_only": True,
        "decision_logits_exact_frozen_baseline": True,
        "paired_objectnav_baseline_correct_eligible": True,
        "deferred_controls": ["coordinate", "wrong_scene"],
    }


def validate_v175_bounded_source_pilot_report(
    report: Mapping[str, Any], *, adapter_sha256: str
) -> dict[str, Any]:
    """Admit only the train-heldout-positive bounded v171 source for a pilot.

    This is deliberately separate from v172's failed learned hard-trust
    deployment.  The pilot ignores every learned trust parameter and always
    applies the already audited, margin-bounded source delta when local point
    evidence exists.  It is eligible only for the preregistered two-episode
    direction test, never for a formal efficacy claim.
    """

    if not (
        report.get("schema")
        == "nav3r-mtu3d-ptv3-onpolicy-trust-training/v172"
        and report.get("status") == "phase1_ready"
        and report.get("fusion_mode") == "objectnav_v172"
        and report.get("architecture_smoke_use_final_state") is True
        and int(report.get("optimizer_steps", -1)) == 2
        and report.get("formal_hm3d_validation_touched") is False
        and report.get("formal_validation_touched") is False
        and report.get("adapter_checkpoint_sha256") == adapter_sha256
    ):
        raise RuntimeError("v175 bounded-source pilot report identity is invalid")
    source = report.get("v172_always_open_bounded_source_selection") or {}
    baseline = float(source.get("baseline_online_action_accuracy", float("nan")))
    correct = float(source.get("online_action_accuracy", float("nan")))
    if not (
        int(source.get("sample_count", 0)) == 602
        and int(source.get("scene_count", 0)) == 29
        and correct > baseline
        and int(source.get("online_action_rescue_count", 0))
        > int(source.get("online_action_harm_count", 0))
        and source.get("decision_logits_exact_baseline_every_record") is True
    ):
        raise RuntimeError("v175 bounded source lacks positive heldout-train evidence")
    labels = report.get("v172_onpolicy_label_acceptance") or {}
    cached = report.get("v172_cached_baseline_contract") or {}
    dynamic = report.get("v172_dynamic_onpolicy_trust_audit") or {}
    frozen = report.get("frozen_integrity") or {}
    if not (
        labels.get("passed") is True
        and labels.get("rollout_policy") == "frozen_v171_point_policy"
        and cached.get("shared_task_reproduction_exact") is True
        and dynamic.get("passed") is True
        and dynamic.get("all_three_early_layers_executed_with_local_points") is True
        and dynamic.get("ptv3_zero_ground_logits_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_decision_logits_exact_cached_baseline") is True
        and frozen
        and all(value is True for value in frozen.values())
    ):
        raise RuntimeError("v175 source/frozen/zero audit is incomplete")
    return {
        "schema": "nav3r-v175-always-open-bounded-source-pilot-acceptance/v1",
        "role": "two_episode_direction_pilot_not_formal_efficacy",
        "adapter_sha256": adapter_sha256,
        "heldout_train_sample_count": int(source["sample_count"]),
        "heldout_train_scene_count": int(source["scene_count"]),
        "heldout_train_online_action_gain": correct - baseline,
        "heldout_train_rescue_count": int(source["online_action_rescue_count"]),
        "heldout_train_harm_count": int(source["online_action_harm_count"]),
        "learned_trust_parameters_used": False,
        "bounded_source_gate_mode": "raw_always_open_when_local_evidence_exists",
        "decision_logits_exact_frozen_baseline": True,
        "ptv3_zero_exact_frozen_baseline": True,
    }


def validate_v178_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit only the selected train-only early-quality adapter online."""

    if report.get("schema") != (
        "nav3r-mtu3d-ptv3-early-quality-gate-training/v178"
    ):
        raise RuntimeError("v178 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v178" or report.get(
        "status"
    ) != "pass":
        raise RuntimeError("v178 training report did not pass its safety panel")
    if report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v178 adapter/report checkpoint identity mismatch")
    for key in (
        "official_hm3d_train_only",
        "official_train_split_only",
        "controls_evaluated",
        "controls_evaluated_only_after_checkpoint_freeze",
        "shared_point_free_task_adapter_used",
        "same_shared_task_delta_for_baseline_correct_and_controls",
    ):
        if report.get(key) is not True:
            raise RuntimeError(f"v178 required protocol flag failed: {key}")
    for key in (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "controls_used_for_training",
        "controls_used_for_checkpoint_selection",
        "external_used_for_training_or_checkpoint_selection",
        "point_modified_query_read_by_shared_task_adapter",
    ):
        if report.get(key) is not False:
            raise RuntimeError(f"v178 leakage flag failed: {key}")
    labels = report.get("v178_onpolicy_label_acceptance") or {}
    if not (
        labels.get("passed") is True
        and labels.get("rollout_policy")
        == "frozen_v175_bounded_source_policy"
    ):
        raise RuntimeError("v178 bounded-onpolicy label provenance is incomplete")
    cached = report.get("v178_cached_baseline_contract") or {}
    if not (
        cached.get("schema")
        == "nav3r-v178-cached-shared-baseline-contract/v1"
        and cached.get("cache_logit_source")
        == "frozen_mtu3d_plus_shared_point_free_task_adapter"
        and cached.get("raw_mtu3d_compared_directly_to_cache") is False
        and cached.get("shared_task_reproduction_exact") is True
        and int(cached.get("checked_forward_count", 0)) > 0
    ):
        raise RuntimeError("v178 cached shared-baseline contract is incomplete")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v178 frozen/optimization integrity failed")
    dynamic = report.get("v178_dynamic_early_quality_audit") or {}
    if not (
        dynamic.get("passed") is True
        and dynamic.get("all_three_early_layers_executed_with_local_points")
        is True
        and dynamic.get(
            "correct_decision_logits_exact_cached_baseline_or_not_applicable"
        )
        is True
        and dynamic.get("ptv3_zero_query_delta_exact_zero") is True
        and dynamic.get("ptv3_zero_all_layer_deltas_exact_zero") is True
        and dynamic.get("ptv3_zero_ground_logits_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_decision_logits_exact_cached_baseline") is True
        and dynamic.get("post_logit_residual_absent") is True
    ):
        raise RuntimeError("v178 dynamic early-quality audit is incomplete")
    if aggregate.get("schema") != (
        "nav3r-objectnav-v178-early-quality-three-seed-aggregate/v1"
    ) or aggregate.get("passed") is not True:
        raise RuntimeError("v178 three-seed aggregate did not pass")
    selection = aggregate.get("predeclared_online_seed_selection") or {}
    seed = int(report.get("seed", -1))
    if not (
        selection.get("rule")
        == "largest_scene_disjoint_onpolicy_online_action_gain_then_lower_harm"
        and selection.get("formal_hm3d_validation_used") is False
        and int(selection.get("selected_seed", -1)) == seed
        and selection.get("selected_adapter_sha256") == adapter_sha256
    ):
        raise RuntimeError("v178 adapter is not the preregistered selected seed")
    return {
        "schema": "nav3r-v178-early-quality-runtime-acceptance/v1",
        "adapter_sha256": adapter_sha256,
        "seed": seed,
        "bounded_onpolicy_train_only": True,
        "candidate_level_early_hard_abstention": True,
        "candidate_relative_early_quality_gate": True,
        "post_logit_residual_absent": True,
        "decision_logits_exact_frozen_baseline": True,
        "paired_objectnav_baseline_correct_eligible": True,
        "deferred_controls": ["coordinate", "wrong_scene"],
    }


def validate_v182_training_report(
    report: Mapping[str, Any],
    *,
    adapter_sha256: str,
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit only the selected frozen two-phase layer3->4 v182 adapter."""

    if report.get("schema") != (
        "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182"
    ):
        raise RuntimeError("v182 training-report schema mismatch")
    if report.get("fusion_mode") != "objectnav_v182_gate" or report.get(
        "status"
    ) != "phase1_ready":
        raise RuntimeError("v182 training report did not pass Phase-B safety gates")
    if report.get("adapter_checkpoint_sha256") != adapter_sha256:
        raise RuntimeError("v182 adapter/report checkpoint identity mismatch")
    for key in (
        "official_hm3d_train_only",
        "official_train_split_only",
        "shared_point_free_task_adapter_used",
        "same_shared_task_delta_for_baseline_correct_and_controls",
        "controls_evaluated_only_after_checkpoint_freeze",
        "external_causal_evaluation_deferred",
    ):
        if report.get(key) is not True:
            raise RuntimeError(f"v182 required protocol flag failed: {key}")
    for key in (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "controls_used_for_training",
        "controls_used_for_checkpoint_selection",
        "external_used_for_training_or_checkpoint_selection",
        "point_modified_query_read_by_shared_task_adapter",
    ):
        if report.get(key) is not False:
            raise RuntimeError(f"v182 leakage flag failed: {key}")
    labels = report.get("v182_onpolicy_label_acceptance") or {}
    label_checks = labels.get("checks") or {}
    if not (
        labels.get("passed") is True
        and labels.get("rollout_policy") == "frozen_v175_bounded_source_policy"
        and labels.get("labels_used_only_after_policy_action") is True
        and label_checks.get(
            "teacher_computed_after_action_and_never_controls_rollout"
        ) is True
    ):
        raise RuntimeError("v182 bounded-onpolicy label provenance is incomplete")
    frozen = report.get("frozen_integrity") or {}
    if not frozen or any(value is not True for value in frozen.values()):
        raise RuntimeError("v182 frozen/optimization integrity failed")
    dynamic = report.get("v182_dynamic_layer34_source_audit") or {}
    if not (
        dynamic.get("passed") is True
        and dynamic.get("single_insertion_after_layer3_before_layer4") is True
        and dynamic.get("frozen_source_raw_query_delta_nonzero") is True
        and dynamic.get("trained_public_gate_nonzero") is True
        and dynamic.get("coordinate_changes_public_query_or_logits") is True
        and dynamic.get("ptv3_zero_public_query_delta_exact_zero") is True
        and dynamic.get("ptv3_zero_public_ground_exact_cached_baseline") is True
        and dynamic.get("ptv3_zero_public_decision_exact_cached_baseline") is True
    ):
        raise RuntimeError("v182 dynamic layer3->4 audit is incomplete")
    source = report.get("v182_frozen_source_load") or {}
    if not (
        source.get("schema") == "nav3r-mtu3d-ptv3-layer34-source/v182"
        and source.get("complete") is True
        and report.get("v182_frozen_source_adapter_sha256")
    ):
        raise RuntimeError("v182 frozen Phase-A source provenance is incomplete")
    if aggregate.get("schema") != (
        "nav3r-objectnav-v182-layer34-three-seed-aggregate/v1"
    ) or aggregate.get("passed") is not True:
        raise RuntimeError("v182 three-seed direction aggregate did not pass")
    selection = aggregate.get("predeclared_online_seed_selection") or {}
    seed = int(report.get("seed", -1))
    if not (
        selection.get("rule")
        == (
            "largest_heldout_train_online_action_gain_then_lower_harm_"
            "then_larger_ground_gain"
        )
        and selection.get("formal_hm3d_validation_used") is False
        and int(selection.get("selected_seed", -1)) == seed
        and selection.get("selected_adapter_sha256") == adapter_sha256
    ):
        raise RuntimeError("v182 adapter is not the preregistered selected seed")
    return {
        "schema": "nav3r-v182-layer34-quality-runtime-acceptance/v1",
        "adapter_sha256": adapter_sha256,
        "source_adapter_sha256": report["v182_frozen_source_adapter_sha256"],
        "seed": seed,
        "bounded_onpolicy_train_only": True,
        "single_insertion_after_layer3_before_layer4": True,
        "candidate_local_ptv3_source": True,
        "candidate_reconstruction_quality_gate": True,
        "post_logit_residual_absent": True,
        "ptv3_zero_exact_frozen_baseline": True,
        "paired_objectnav_baseline_correct_eligible": True,
        "deferred_controls": ["coordinate", "semantic", "wrong_scene"],
    }


def build_v182_runtime_system(
    system_cls, point_encoder, navigation_model, *, device
):
    """Construct v182 with the exact public constructor used during training."""
    return system_cls(
        point_encoder,
        navigation_model,
        point_feature_dim=1088,
        semantic_feature_dim=768,
        lora_rank=8,
        quality_rank=16,
        quality_hidden_dim=32,
    ).to(device)


def validate_v177_bounded_source_capture_report(
    report: Mapping[str, Any], *, adapter_sha256: str
) -> dict[str, Any]:
    """Admit the same frozen bounded source only for official-train capture."""

    accepted = validate_v175_bounded_source_pilot_report(
        report, adapter_sha256=adapter_sha256
    )
    accepted.update(
        {
            "schema": "nav3r-v177-bounded-source-training-capture-acceptance/v1",
            "role": "official_hm3d_train_onpolicy_capture_not_efficacy",
            "rollout_policy": "frozen_v175_bounded_source_policy",
            "formal_hm3d_validation_touched": False,
        }
    )
    return accepted


def reconstruction_quality_snapshot(
    *,
    last_attempt: Mapping[str, Any] | None,
    last_accepted: Mapping[str, Any] | None,
    attempted_updates: int,
    accepted_updates: int,
    rejected_updates: int,
) -> dict[str, Any]:
    """Return only deployment-visible scalar reconstruction diagnostics."""

    attempted = int(attempted_updates)
    accepted = int(accepted_updates)
    rejected = int(rejected_updates)
    if min(attempted, accepted, rejected) < 0 or accepted + rejected != attempted:
        raise ValueError("reconstruction update counters are inconsistent")
    scalar_keys = (
        "metric_depth_error_median_m",
        "metric_depth_error_p90_m",
        "scale_match_count",
        "ptv3_trusted_voxels",
        "candidate_ptv3_trusted_voxels",
        "cumulative_points",
        "rgbd_depth_scale",
        "rgbd_depth_offset",
        "reconstruction_input_translation_m",
        "reconstruction_input_rotation_deg",
    )

    def selected(runtime: Mapping[str, Any] | None) -> dict[str, Any]:
        runtime = runtime or {}
        output = {}
        for key in scalar_keys:
            value = runtime.get(key)
            if isinstance(value, (bool, int, float)) and math.isfinite(float(value)):
                output[key] = value
        accepted_flag = runtime.get("zplusm_update_accepted")
        output["zplusm_update_accepted"] = (
            bool(accepted_flag) if isinstance(accepted_flag, bool) else None
        )
        return output

    return {
        "schema": "nav3r-zplusm-reconstruction-quality-snapshot/v1",
        "attempted_updates": attempted,
        "accepted_updates": accepted,
        "rejected_updates": rejected,
        "acceptance_rate": accepted / attempted if attempted else 0.0,
        "last_attempt": selected(last_attempt),
        "last_accepted": selected(last_accepted),
        "goal_coordinates_used": False,
    }


def attach_runtime_online_decision_index(
    batch: MutableMapping[str, Any],
    *,
    adapter_kind: str | None,
    current_decision_index: int,
    device: torch.device,
) -> None:
    """Mirror the cached on-policy decision index in online deployment.

    V166 and v172 both choose the deployable candidate class with the same
    official online rule used during training (the first four decisions are
    forced frontier).  Runtime must therefore pass the current request's
    zero-based decision index, not a teacher label or a previous request.
    Earlier adapters do not consume this field and remain untouched.
    """

    if adapter_kind not in {"candidate_local_v166", "candidate_local_v172"}:
        return
    if current_decision_index < 0:
        raise RuntimeError(
            f"{adapter_kind} online decision index is unavailable"
        )
    batch["nav3r_decision_index"] = torch.tensor(
        [current_decision_index], dtype=torch.long, device=device
    )


def geometry_pose_key(sensor_pose_c2w: np.ndarray) -> bytes:
    """Return a stable key for an already-observed static Habitat view.

    Habitat scenes are static, so revisiting the same metric camera pose cannot
    add geometry.  Quantizing only the sensor pose (never RGB content or goal
    information) also makes round-trip rotations robust to insignificant
    floating-point quaternion noise.
    """

    pose = np.asarray(sensor_pose_c2w, dtype=np.float32)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"sensor_pose_c2w must be one finite 4x4 matrix, got {pose.shape}")
    return np.round(pose[:3, :4], decimals=5).tobytes()


def relative_pose_motion(
    first_sensor_pose_c2w: np.ndarray,
    last_sensor_pose_c2w: np.ndarray,
) -> tuple[float, float]:
    """Return translation metres and rotation degrees between two sensor poses."""

    first = np.asarray(first_sensor_pose_c2w, dtype=np.float64)
    last = np.asarray(last_sensor_pose_c2w, dtype=np.float64)
    if first.shape != (4, 4) or last.shape != (4, 4):
        raise ValueError("relative-pose audit requires two 4x4 transforms")
    if not np.isfinite(first).all() or not np.isfinite(last).all():
        raise ValueError("relative-pose audit received non-finite transforms")
    translation_m = float(np.linalg.norm(last[:3, 3] - first[:3, 3]))
    relative_rotation = first[:3, :3].T @ last[:3, :3]
    cosine = float(np.clip((np.trace(relative_rotation) - 1.0) * 0.5, -1.0, 1.0))
    rotation_deg = float(np.degrees(np.arccos(cosine)))
    return translation_m, rotation_deg


def select_zplusm_reconstruction_input(
    *,
    images: np.ndarray,
    depths: np.ndarray,
    poses: np.ndarray,
    reconstruction_window_views: int,
    rejection_state_policy: str,
    pending_last_accepted_anchor_rebootstrap: bool,
    last_accepted_rgb: np.ndarray | None,
    last_accepted_depth: np.ndarray | None,
    last_accepted_pose: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Select a causal two-view restart input without any goal information."""

    use_anchor = bool(
        rejection_state_policy == "reset_last_accepted_anchor"
        and pending_last_accepted_anchor_rebootstrap
        and last_accepted_rgb is not None
        and last_accepted_depth is not None
        and last_accepted_pose is not None
    )
    if use_anchor:
        return (
            np.stack((last_accepted_rgb, np.asarray(images[-1]).copy())),
            np.stack((last_accepted_depth, np.asarray(depths[-1]).copy())),
            np.stack((last_accepted_pose, np.asarray(poses[-1]).copy())),
            "last_accepted_anchor_plus_current",
        )
    selected_images = images[-int(reconstruction_window_views) :]
    return (
        selected_images,
        depths[-len(selected_images) :],
        poses[-len(selected_images) :],
        "recent_observation_window",
    )


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


def clone_tensor_container(value: Any) -> Any:
    """Clone MTU3D's mutable batch tensors between baseline/fused branches."""
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: clone_tensor_container(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_tensor_container(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_tensor_container(item) for item in value)
    return value


PRE_PTV3_COORDINATE_CONTROL_MODES = frozenset(
    {
        "pre_ptv3_coordinate_binding_shuffle",
        "pre_ptv3_axis_scramble",
    }
)


def _deterministic_derangement(
    indices: torch.Tensor, *, identity: str
) -> torch.Tensor:
    """Return a target-independent derangement on the same device as indices."""

    count = int(indices.numel())
    if count < 2:
        return indices.clone()
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
    cpu_indices = indices.detach().cpu()
    for _ in range(32):
        order = torch.randperm(count, generator=generator)
        candidate = cpu_indices[order]
        if not bool((candidate == cpu_indices).any()):
            return candidate.to(indices.device)
    shift = 1 + int.from_bytes(digest[8:12], "little") % (count - 1)
    return torch.roll(indices, shifts=shift)


def apply_pre_ptv3_coordinate_control(
    point_input: Mapping[str, Any], *, mode: str, identity: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Intervene on geometry before the frozen PTv3 forward pass.

    ``coordinate_binding_shuffle`` preserves the exact coordinate point set but
    deranges its association with RGB/normal/features. ``axis_scramble`` uses
    independent derangements per axis and therefore also destroys the cloud's
    surfaces. Both keep feature values and target-free candidate generation
    untouched, then force PTv3 to re-encode the intervened input.
    """

    if mode not in PRE_PTV3_COORDINATE_CONTROL_MODES:
        raise ValueError(f"unsupported pre-PTv3 coordinate control: {mode}")
    output = clone_tensor_container(dict(point_input))
    required = ("coord", "grid_coord", "agent_coord", "feat", "batch")
    missing = [key for key in required if not torch.is_tensor(output.get(key))]
    if missing:
        raise KeyError(f"pre-PTv3 coordinate control lacks tensors: {missing}")
    original = {
        key: output[key].clone()
        for key in ("coord", "grid_coord", "agent_coord", "feat", "batch")
    }
    batch = output["batch"].long()
    for batch_index in sorted(int(value) for value in batch.unique().tolist()):
        indices = (batch == batch_index).nonzero().flatten()
        if indices.numel() < 2:
            continue
        if mode == "pre_ptv3_coordinate_binding_shuffle":
            source = _deterministic_derangement(
                indices,
                identity=f"{identity}|batch={batch_index}|whole-coordinate",
            )
            for key in ("coord", "grid_coord", "agent_coord"):
                output[key][indices] = original[key][source].to(output[key].dtype)
        else:
            for axis in range(3):
                source = _deterministic_derangement(
                    indices,
                    identity=f"{identity}|batch={batch_index}|axis={axis}",
                )
                for key in ("coord", "grid_coord", "agent_coord"):
                    output[key][indices, axis] = original[key][source, axis].to(
                        output[key].dtype
                    )

    valid = torch.ones(len(batch), dtype=torch.bool, device=batch.device)
    displacement = torch.linalg.vector_norm(
        output["agent_coord"].float() - original["agent_coord"].float(), dim=-1
    )
    grid_changed = (output["grid_coord"] != original["grid_coord"]).any(dim=-1)
    original_unique = int(torch.unique(original["grid_coord"], dim=0).shape[0])
    controlled_unique = int(torch.unique(output["grid_coord"], dim=0).shape[0])
    audit = {
        "schema": "nav3r-pre-ptv3-coordinate-control/v156",
        "mode": mode,
        "identity_sha256": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
        "point_count": int(valid.sum()),
        "coordinate_changed_fraction": float((displacement > 1.0e-6).float().mean()),
        "grid_coordinate_changed_fraction": float(grid_changed.float().mean()),
        "agent_coordinate_displacement_m": {
            "mean": float(displacement.mean()),
            "median": float(displacement.median()),
            "maximum": float(displacement.max()),
        },
        "input_feature_tensor_exact": torch.equal(output["feat"], original["feat"]),
        "batch_tensor_exact": torch.equal(output["batch"], original["batch"]),
        "original_unique_grid_coordinate_count": original_unique,
        "controlled_unique_grid_coordinate_count": controlled_unique,
        "ptv3_reencoded_after_intervention": True,
        "goal_coordinates_used": False,
        "navigation_outcomes_used": False,
    }
    return output, audit


def move_tensor_container(value: Any, device: torch.device) -> Any:
    """Move a nested captured decision artifact to one inference device."""

    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_tensor_container(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_tensor_container(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_tensor_container(item, device) for item in value)
    return value


def _recompute_candidate_local_summary(local: dict[str, Any]) -> None:
    mask = local["local_point_mask"].bool()
    shell = local["local_shell_index"].long()
    local["local_has_evidence"] = mask.any(dim=-1)
    shell_count = int(local["local_shell_counts"].shape[-1])
    local["local_shell_counts"] = torch.stack(
        [((shell == index) & mask).sum(dim=-1) for index in range(shell_count)],
        dim=-1,
    )
    if torch.is_tensor(local.get("local_semantic_mask")):
        local["local_semantic_mask"] &= mask
        local["local_semantic_coverage"] = (
            local["local_semantic_mask"].sum(dim=-1).float()
            / mask.sum(dim=-1).clamp_min(1).float()
        )


def _candidate_control_derangement(candidates: list[int]) -> dict[int, int]:
    """Map every evidence-bearing candidate to a different fixed candidate."""

    if len(candidates) < 2:
        return {}
    sources = candidates[-1:] + candidates[:-1]
    mapping = dict(zip(candidates, sources))
    if any(target == source for target, source in mapping.items()):
        raise RuntimeError("online control candidate permutation has a fixed point")
    return mapping


def apply_candidate_local_control(
    local: dict[str, Any], mode: str
) -> dict[str, Any]:
    """Apply a fixed online causal control without changing MTU3D candidates."""

    if mode == "none":
        return local
    output = clone_tensor_container(local)
    if mode == "ptv3_backbone_zero":
        output["local_backbone_features"].zero_()
        return output
    if mode == "semantic_zero":
        # Keep the validity mask so the PTv3/geometry tokens remain active.
        output["local_semantic_features"].zero_()
        return output
    if mode == "coordinate_shuffle":
        mask = output["local_point_mask"].bool()
        query = output["query_locs"][..., :3].unsqueeze(-2)
        relative = output["local_point_locs"] - query
        for batch_index in range(mask.shape[0]):
            candidates = [
                index
                for index in range(mask.shape[1])
                if bool(mask[batch_index, index].any())
            ]
            mapping = _candidate_control_derangement(candidates)
            if not mapping:
                for target_index in candidates:
                    target_points = mask[
                        batch_index, target_index
                    ].nonzero().flatten()
                    output["local_point_locs"][
                        batch_index, target_index, target_points
                    ] = query[batch_index, target_index]
                    output["local_point_distance"][
                        batch_index, target_index, target_points
                    ] = 0
                    output["local_shell_index"][
                        batch_index, target_index, target_points
                    ] = 0
                continue
            for target_index, source_index in mapping.items():
                target_points = mask[
                    batch_index, target_index
                ].nonzero().flatten()
                source_points = mask[
                    batch_index, source_index
                ].nonzero().flatten()
                # Candidate-local arrays are shell ordered; reverse the source
                # point order so feature-to-shell binding is actually broken.
                coordinate_sources = torch.flip(source_points, dims=(0,))
                chosen = coordinate_sources[
                    torch.arange(len(target_points), device=source_points.device)
                    % len(coordinate_sources)
                ]
                shuffled = relative[
                    batch_index, source_index, chosen
                ].clone()
                output["local_point_locs"][
                    batch_index, target_index, target_points
                ] = query[batch_index, target_index] + shuffled
                distance = torch.linalg.vector_norm(shuffled.float(), dim=-1).to(
                    output["local_point_distance"].dtype
                )
                output["local_point_distance"][
                    batch_index, target_index, target_points
                ] = distance
                shell = torch.full_like(distance, 2, dtype=torch.long)
                shell[distance < 1.5] = 1
                shell[distance < 0.5] = 0
                output["local_shell_index"][
                    batch_index, target_index, target_points
                ] = shell.to(output["local_shell_index"].dtype)
        _recompute_candidate_local_summary(output)
        return output
    if mode == "semantic_shuffle":
        valid = (
            output["local_point_mask"].bool()
            & output["local_semantic_mask"].bool()
        )
        source = clone_tensor_container(local)
        for batch_index in range(valid.shape[0]):
            candidates = [
                index
                for index in range(valid.shape[1])
                if bool(valid[batch_index, index].any())
            ]
            mapping = _candidate_control_derangement(candidates)
            if not mapping:
                for target_index in candidates:
                    target_points = valid[
                        batch_index, target_index
                    ].nonzero().flatten()
                    output["local_semantic_features"][
                        batch_index, target_index, target_points
                    ] = 0
                    if torch.is_tensor(
                        output.get("local_semantic_nearest_segment_distance_m")
                    ):
                        output["local_semantic_nearest_segment_distance_m"][
                            batch_index, target_index, target_points
                        ] = 0
                continue
            for target_index, source_index in mapping.items():
                target_points = valid[
                    batch_index, target_index
                ].nonzero().flatten()
                source_points = valid[
                    batch_index, source_index
                ].nonzero().flatten()
                chosen = source_points[
                    torch.arange(len(target_points), device=source_points.device)
                    % len(source_points)
                ]
                for key in (
                    "local_semantic_features",
                    "local_semantic_nearest_segment_distance_m",
                ):
                    if torch.is_tensor(output.get(key)):
                        output[key][
                            batch_index, target_index, target_points
                        ] = source[key][
                            batch_index, source_index, chosen
                        ].to(output[key].dtype)
        _recompute_candidate_local_summary(output)
        return output
    if mode == "zero_point_evidence":
        for key in (
            "local_backbone_features",
            "local_point_locs",
            "local_point_distance",
            "local_confidence",
            "local_semantic_features",
            "local_semantic_nearest_segment_distance_m",
            "local_observation_count",
            "local_age",
        ):
            if torch.is_tensor(output.get(key)):
                output[key].zero_()
        output["local_point_mask"].zero_()
        output["local_shell_index"].fill_(-1)
        output["local_semantic_mask"].zero_()
        _recompute_candidate_local_summary(output)
        return output
    if mode != "candidate_binding_shuffle":
        raise ValueError(f"unsupported candidate-local control: {mode}")

    query_valid = local["query_valid"][0].bool()
    valid_count = int(query_valid.sum().item())
    if valid_count < 2:
        return apply_candidate_local_control(local, "zero_point_evidence")
    source = clone_tensor_container(local)
    copied_keys = (
        "local_backbone_features",
        "local_point_distance",
        "local_point_mask",
        "local_shell_index",
        "local_confidence",
        "local_semantic_features",
        "local_semantic_mask",
        "local_semantic_nearest_segment_distance_m",
        "local_observation_count",
        "local_age",
    )
    # Fixed non-identity cyclic shift: same evidence quantity, wrong candidate.
    source_indices = torch.roll(
        torch.arange(valid_count, device=query_valid.device), shifts=1
    )
    output = apply_candidate_local_control(local, "zero_point_evidence")
    for target_index, source_index in enumerate(source_indices.tolist()):
        for key in copied_keys:
            if torch.is_tensor(output.get(key)) and torch.is_tensor(source.get(key)):
                output[key][0, target_index] = source[key][0, source_index]
        relative = (
            source["local_point_locs"][0, source_index]
            - source["query_locs"][0, source_index, :3].unsqueeze(0)
        )
        output["local_point_locs"][0, target_index] = (
            output["query_locs"][0, target_index, :3].unsqueeze(0) + relative
        )
    _recompute_candidate_local_summary(output)
    return output


def transplant_wrong_scene_memory_matched(
    target: Mapping[str, Any], source: Mapping[str, Any], *, seed: int
) -> dict[str, Any]:
    """Replace content with another scene while preserving target evidence mass.

    Candidate slots, per-candidate point counts, semantic-valid counts and tensor
    shapes remain exactly those of ``target``.  Only source-scene PTv3 features,
    relative geometry and lifted semantic values are transplanted.  This avoids
    the old confound in which a wrong cloud could win merely because it supplied
    more tokens or covered more candidates.
    """

    output = apply_candidate_local_control(dict(target), "zero_point_evidence")
    target_query_valid = target["query_valid"][0].bool()
    source_query_valid = source["query_valid"][0].bool()
    target_candidates = target_query_valid.nonzero().flatten().tolist()
    source_candidates = source_query_valid.nonzero().flatten().tolist()
    if not target_candidates or not source_candidates:
        return output

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    order = torch.randperm(len(source_candidates), generator=generator).tolist()
    source_candidates = [source_candidates[index] for index in order]
    point_keys = (
        "local_backbone_features",
        "local_point_distance",
        "local_shell_index",
        "local_confidence",
        "local_observation_count",
        "local_age",
    )
    semantic_keys = (
        "local_semantic_features",
        "local_semantic_nearest_segment_distance_m",
    )
    for target_offset, target_index in enumerate(target_candidates):
        target_point_positions = (
            target["local_point_mask"][0, target_index].bool().nonzero().flatten()
        )
        target_semantic_positions = (
            (
                target["local_point_mask"][0, target_index].bool()
                & target["local_semantic_mask"][0, target_index].bool()
            )
            .nonzero()
            .flatten()
        )
        if not len(target_point_positions):
            continue

        preferred = source_candidates[target_offset % len(source_candidates)]
        ranked_source_candidates = [preferred] + [
            value for value in source_candidates if value != preferred
        ]
        source_index = next(
            (
                value
                for value in ranked_source_candidates
                if int(source["local_point_mask"][0, value].bool().sum().item()) > 0
            ),
            None,
        )
        if source_index is None:
            continue
        source_point_positions = (
            source["local_point_mask"][0, source_index].bool().nonzero().flatten()
        )
        repeats = (
            torch.arange(len(target_point_positions), device=source_point_positions.device)
            % len(source_point_positions)
        )
        chosen_source_points = source_point_positions[repeats]
        output["local_point_mask"][0, target_index, target_point_positions] = True
        for key in point_keys:
            if torch.is_tensor(output.get(key)) and torch.is_tensor(source.get(key)):
                output[key][0, target_index, target_point_positions] = source[key][
                    0, source_index, chosen_source_points
                ].to(output[key].dtype)
        relative = source["local_point_locs"][0, source_index, chosen_source_points] - source[
            "query_locs"
        ][0, source_index, :3].unsqueeze(0)
        output["local_point_locs"][0, target_index, target_point_positions] = output[
            "query_locs"
        ][0, target_index, :3].unsqueeze(0) + relative.to(
            output["local_point_locs"].dtype
        )

        if len(target_semantic_positions):
            semantic_pool = (
                (
                    source["local_point_mask"][0, source_index].bool()
                    & source["local_semantic_mask"][0, source_index].bool()
                )
                .nonzero()
                .flatten()
            )
            if not len(semantic_pool):
                semantic_candidates = [
                    value
                    for value in source_candidates
                    if int(
                        (
                            source["local_point_mask"][0, value].bool()
                            & source["local_semantic_mask"][0, value].bool()
                        ).sum().item()
                    )
                    > 0
                ]
                if semantic_candidates:
                    semantic_source_index = semantic_candidates[
                        target_offset % len(semantic_candidates)
                    ]
                    semantic_pool = (
                        (
                            source["local_point_mask"][0, semantic_source_index].bool()
                            & source["local_semantic_mask"][0, semantic_source_index].bool()
                        )
                        .nonzero()
                        .flatten()
                    )
                else:
                    semantic_source_index = None
            else:
                semantic_source_index = source_index
            if len(semantic_pool):
                repeats = (
                    torch.arange(
                        len(target_semantic_positions), device=semantic_pool.device
                    )
                    % len(semantic_pool)
                )
                chosen_semantics = semantic_pool[repeats]
                output["local_semantic_mask"][
                    0, target_index, target_semantic_positions
                ] = True
                for key in semantic_keys:
                    if torch.is_tensor(output.get(key)) and torch.is_tensor(source.get(key)):
                        output[key][0, target_index, target_semantic_positions] = source[key][
                            0, semantic_source_index, chosen_semantics
                        ].to(output[key].dtype)
    _recompute_candidate_local_summary(output)
    return output


def load_wrong_scene_bank(path: Path) -> list[dict[str, Any]]:
    """Load train-only cache metadata used by the online wrong-scene control."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("schema") != "nav3r-online-wrong-scene-bank-row/v30":
                raise ValueError(
                    f"wrong-scene bank row {line_number} has an unsafe schema"
                )
            required = {
                "episode_identity_sha256",
                "scene_id",
                "decision_index",
                "candidate_count",
                "candidate_with_point_evidence_count",
                "training_cache_path",
            }
            missing = sorted(required.difference(row))
            if missing:
                raise ValueError(
                    f"wrong-scene bank row {line_number} lacks {missing}"
                )
            if str(row.get("split", "")) != "train":
                raise ValueError(
                    f"wrong-scene bank row {line_number} is not official train"
                )
            if (
                row.get("contains_teacher_decision") is not False
                or row.get("contains_navigation_outcome") is not False
                or row.get("contains_goal_coordinates") is not False
            ):
                raise ValueError(
                    f"wrong-scene bank row {line_number} is not sanitized"
                )
            cache = Path(row["training_cache_path"])
            if not cache.is_file():
                raise FileNotFoundError(cache)
            rows.append(row)
    if len({str(row["scene_id"]) for row in rows}) < 3:
        raise ValueError("wrong-scene bank needs at least three train scenes")
    return rows


def select_wrong_scene_source(
    rows: list[dict[str, Any]],
    *,
    target_scene_id: str,
    target_category: str,
    target_decision_index: int,
    target_candidate_count: int,
    target_covered_candidate_count: int,
    target_local_token_count: int,
    replica: int,
) -> dict[str, Any]:
    """Select one fixed, train-only, different-scene cache without outcomes."""

    if replica not in (1, 2, 3):
        raise ValueError("online wrong-scene replica must be 1, 2, or 3")
    ranked = sorted(
        (
            row
            for row in rows
            if str(row["scene_id"]) != str(target_scene_id)
            and (
                not target_category
                or str(row.get("object_category", "")) == str(target_category)
            )
        ),
        key=lambda row: (
            abs(int(row.get("decision_index", 0)) - int(target_decision_index)),
            abs(int(row.get("candidate_count", 0)) - int(target_candidate_count)),
            abs(
                int(row.get("candidate_with_point_evidence_count", 0))
                - int(target_covered_candidate_count)
            ),
            abs(
                int(row.get("local_token_count", target_local_token_count))
                - int(target_local_token_count)
            ),
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        ),
    )
    distinct_scenes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in ranked:
        scene = str(row["scene_id"])
        if scene in seen:
            continue
        seen.add(scene)
        distinct_scenes.append(row)
    if len(distinct_scenes) < 3:
        raise RuntimeError("fewer than three different train source scenes remain")
    return distinct_scenes[replica - 1]


def load_validated_wrong_scene_memory(
    row: Mapping[str, Any], device: torch.device
) -> dict[str, Any]:
    path = Path(row["training_cache_path"])
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "nav3r-online-candidate-local-decision-cache/v26":
        raise ValueError(f"unsupported wrong-scene cache schema at {path}")
    if bool(payload.get("goal_coordinates_in_artifact")):
        raise ValueError(f"goal coordinates found in wrong-scene cache {path}")
    if not bool(payload.get("captured_before_policy_decision")):
        raise ValueError(f"post-decision wrong-scene cache rejected: {path}")
    if (
        str(payload.get("episode_identity_sha256"))
        != str(row["episode_identity_sha256"])
        or int(payload.get("decision_index", -1)) != int(row["decision_index"])
    ):
        raise ValueError(f"wrong-scene bank/cache identity mismatch at {path}")
    return move_tensor_container(payload["local_memory"], device)


def capture_tensor_container(value: Any, *, compress_local: bool = False) -> Any:
    """Detach a causal cache to CPU, optionally halving frozen local features."""
    if torch.is_tensor(value):
        result = value.detach().cpu()
        if compress_local and result.is_floating_point():
            result = result.to(torch.float16)
        return result
    if isinstance(value, dict):
        return {
            key: capture_tensor_container(
                item,
                compress_local=bool(
                    compress_local
                    or key
                    in {
                        "local_backbone_features",
                        "local_semantic_features",
                    }
                ),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            capture_tensor_container(item, compress_local=compress_local)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            capture_tensor_container(item, compress_local=compress_local)
            for item in value
        )
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--stage2-checkpoint-profile",
        choices=("ovon", "pretrain_all", "sg3d"),
        default="ovon",
    )
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--adapter-report",
        type=Path,
        help=(
            "immutable training report required for fail-closed v152/v170 or "
            "exploratory v166 deployment"
        ),
    )
    parser.add_argument(
        "--v170-fast-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v170 fast aggregate required before "
            "paired ObjectNav baseline/correct deployment"
        ),
    )
    parser.add_argument(
        "--v171-fast-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v171 moderate aggregate required "
            "before paired ObjectNav baseline/correct deployment"
        ),
    )
    parser.add_argument(
        "--v172-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v172 on-policy trust aggregate "
            "required before ObjectNav deployment"
        ),
    )
    parser.add_argument(
        "--v178-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v178 bounded-onpolicy early-quality "
            "aggregate required before ObjectNav deployment"
        ),
    )
    parser.add_argument(
        "--v182-aggregate-report",
        type=Path,
        help=(
            "immutable passed three-seed v182 layer3-to-layer4 quality-gate "
            "aggregate required before ObjectNav deployment"
        ),
    )
    parser.add_argument(
        "--enable-v183-active-class-safe",
        action="store_true",
        help=(
            "deploy the frozen v182 early layer3-to-layer4 point branch through "
            "the immutable v183 active-class safety arbitration"
        ),
    )
    parser.add_argument(
        "--v183-mechanism-report",
        type=Path,
        help=(
            "immutable official-HM3D-train held-out active-class mechanism "
            "analysis required by --enable-v183-active-class-safe"
        ),
    )
    parser.add_argument(
        "--allow-v182b-bare-adapter",
        action="store_true",
        help=(
            "bare-frame program (2026-09-18): admit a v182-architecture adapter "
            "whose provenance is the BARE frozen MTU3D reference frame (no shared "
            "point-free task adapter anywhere; on-policy labels collected by "
            "rollout_policy frozen_mtu3d_baseline). Requires the v182b bare "
            "training report and three-seed aggregate and, with v183, the v182b "
            "bare mechanism report; forbids --task-adapter. Default off keeps "
            "the original v182/v183 admission byte-for-byte unchanged"
        ),
    )
    parser.add_argument(
        "--v182b-pipeline-smoke-only",
        action="store_true",
        help=(
            "bare-frame program: chain-smoke-only companion of "
            "--allow-v182b-bare-adapter. Keeps every structural and binding "
            "check of the v182b admission but admits fixture reports and waives "
            "the numeric mechanism gates; both runtime acceptances are stamped "
            "pipeline_smoke_only=true so the records can never pass as evidence. "
            "The runner forwards it only together with --allow-objectnav-chain-smoke"
        ),
    )
    parser.add_argument(
        "--allow-v182b-exploratory-provenance",
        action="store_true",
        help=(
            "bare-frame program (2026-09-19, lead-approved, NOT confirmatory): "
            "companion of --allow-v182b-bare-adapter that admits EXPLORATORY "
            "best-seed provenance (aggregate / mechanism report marked "
            "exploratory=true, confirmatory=false, selected_by=exploratory_best_seed; "
            "efficacy gates waived and listed, every integrity/binding/provenance "
            "check kept). Both runtime acceptances then carry "
            "exploratory_best_seed=true and confirmatory=false with the "
            "NOT_CONFIRMATORY banner, so every record is self-labelling. Without "
            "this flag exploratory provenance is refused; confirmatory provenance "
            "is refused WITH it"
        ),
    )
    parser.add_argument(
        "--allow-v175-bounded-source-pilot",
        action="store_true",
        help=(
            "Run the v172 checkpoint only as the deterministic always-open "
            "bounded early-source v175 two-episode direction pilot; learned "
            "trust parameters and v172 aggregate are forbidden"
        ),
    )
    parser.add_argument(
        "--allow-v177-bounded-source-training-capture",
        action="store_true",
        help=(
            "Run the immutable v175 always-open bounded source only to capture "
            "official-HM3D-train on-policy states for the next quality gate"
        ),
    )
    parser.add_argument(
        "--allow-v166-exploratory-oof",
        action="store_true",
        help=(
            "explicitly allow a fold-specific v166 adapter only for an "
            "official-train external-fold closed-loop pilot; this does not "
            "authorize HM3D dev or a formal efficacy claim"
        ),
    )
    parser.add_argument(
        "--v166-deployment-candidate-multiplier",
        type=float,
        default=float(os.environ.get("NAV3R_V166_CANDIDATE_MULTIPLIER", "1.0")),
        help="deployment-only multiplier for the frozen v166 candidate residual",
    )
    parser.add_argument(
        "--v166-deployment-type-multiplier",
        type=float,
        default=float(os.environ.get("NAV3R_V166_TYPE_MULTIPLIER", "1.0")),
        help="deployment-only multiplier for the frozen v166 object/frontier residual",
    )
    parser.add_argument(
        "--task-adapter",
        type=Path,
        help=(
            "optional frozen point-free MTU3D task/STOP adapter shared by "
            "the VLN baseline and point policy"
        ),
    )
    parser.add_argument("--fastsam-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-source", type=Path, required=True)
    parser.add_argument("--fastsam-source-parent", type=Path, required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--mvsplat-checkpoint", type=Path, required=True)
    parser.add_argument("--mvsplat-config", type=Path, required=True)
    parser.add_argument("--policy", choices=("mtu3d_baseline", "nav3r_zplusm_mtu3d"), required=True)
    parser.add_argument("--maximum-cumulative-points", type=int, default=131_072)
    parser.add_argument("--cumulative-voxel-m", type=float, default=0.03)
    parser.add_argument("--minimum-scale-matches", type=int, default=128)
    parser.add_argument("--maximum-median-depth-error-m", type=float, default=0.10)
    parser.add_argument("--maximum-p90-depth-error-m", type=float, default=0.20)
    parser.add_argument("--reconstruction-window-views", type=int, default=2)
    parser.add_argument(
        "--zplusm-rejection-state-policy",
        choices=(
            "reset_recent_pair",
            "retain_rejected_state",
            "reset_last_accepted_anchor",
            "rollback_last_accepted_state",
            "reset_before_rotation_after_rejection",
        ),
        default="reset_recent_pair",
    )
    parser.add_argument(
        "--allow-cpl-no-point-baseline-abstention",
        action="store_true",
        default=(
            os.environ.get(
                "NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION", "0"
            )
            == "1"
        ),
        help=(
            "cpl val36 robustness contract: when no quality-gated reconstruction "
            "exists at a decision, abstain to the exact frozen MTU3D baseline; "
            "the historical default remains fail-closed"
        ),
    )
    parser.add_argument("--sensor-hfov-degrees", type=float, default=42.0)
    parser.add_argument(
        "--candidate-local-control-mode",
        choices=(
            "none",
            "zero_point_evidence",
            "candidate_binding_shuffle",
            "ptv3_backbone_zero",
            "semantic_zero",
            "coordinate_shuffle",
            "semantic_shuffle",
            "pre_ptv3_coordinate_binding_shuffle",
            "pre_ptv3_axis_scramble",
            "raw_rgbd_ptv3",
            "wrong_scene_1",
            "wrong_scene_2",
            "wrong_scene_3",
        ),
        default="none",
    )
    parser.add_argument(
        "--wrong-scene-bank",
        type=Path,
        help=(
            "official-train merged teacher-label JSONL whose pre-decision caches "
            "supply content for wrong_scene_1/2/3 online controls"
        ),
    )
    parser.add_argument(
        "--capture-training-cache",
        action="store_true",
        help=(
            "run target-free ZPlusM/PTv3 beside the frozen MTU3D baseline and "
            "save pre-decision candidate-local tensors requested by the runner"
        ),
    )
    parser.add_argument(
        "--allow-v171-on-policy-training-capture",
        action="store_true",
        help=(
            "allow a frozen accepted v171 policy to control official-train "
            "cache collection while the teacher remains after-decision only"
        ),
    )
    parser.add_argument(
        "--maximum-training-cache-decisions",
        type=int,
        default=20,
        help=(
            "maximum synchronized pre-decision caches saved per train episode; "
            "0 keeps the legacy unlimited behavior.  Once reached, the frozen "
            "baseline rollout continues but the unused ZPlusM/PTv3 sidecar is "
            "disabled for the remainder of that episode"
        ),
    )
    parser.add_argument(
        "--shared-counterfactual-audit-v152",
        action="store_true",
        help=(
            "within each fused decision, reuse one stage-2 batch and local "
            "candidate snapshot to audit zero-point and PTv3-zero exact "
            "identity; valid only for the unmodified current-scene point arm"
        ),
    )
    return parser.parse_args()


def _agent_state(sensor_pose_c2w: np.ndarray, agent_position: np.ndarray) -> Any:
    pose = np.asarray(sensor_pose_c2w, dtype=np.float64)
    sensor_state = SimpleNamespace(
        position=pose[:3, 3].copy(),
        rotation=pose[:3, :3].copy(),
    )
    return SimpleNamespace(
        position=np.asarray(agent_position, dtype=np.float64).copy(),
        sensor_states={"color_sensor": sensor_state},
    )


def _load_adapter_state(
    system: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    """Strict loader matching the released adapter-training script."""
    named = dict(system.named_parameters())
    trainable = {name for name, value in named.items() if value.requires_grad}
    if set(state) != trainable:
        missing = sorted(trainable - set(state))
        unexpected = sorted(set(state) - trainable)
        raise RuntimeError(
            f"adapter state mismatch: missing={missing}, unexpected={unexpected}"
        )
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))



NAV3R_MH = {"spec": {"budget": 16384, "cap": 131072, "kind": "protect", "name": "M5t09", "tau_keep": 0.9}, "pose": None, "protected": {}, "coarse": None, "prep_src": None, "prep_agent": None}
_MH_OFF = 1 << 20


def _mh_vkeys(points, voxel):
    g = np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64) + _MH_OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


def _mh_coarse_merge(pts, cols, conf, obs, last):
    spec = NAV3R_MH["spec"]; cv = spec["coarse_voxel"]; cs = NAV3R_MH["coarse"]
    if cs is None:
        cs = dict(points=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.uint8), conf=np.empty((0,), np.float32), obs=np.empty((0,), np.float32), last=np.empty((0,), np.int64))
    ap = np.concatenate((cs["points"], pts)); ac = np.concatenate((cs["colors"], cols)); af = np.concatenate((cs["conf"], conf)); ao = np.concatenate((cs["obs"], obs)); al = np.concatenate((cs["last"], last))
    if not len(ap):
        NAV3R_MH["coarse"] = cs; return
    uk, inv = np.unique(_mh_vkeys(ap, cv), return_inverse=True); inv = inv.reshape(-1)
    osum = np.zeros(len(uk), np.float32); lmax = np.full(len(uk), -1, np.int64); np.add.at(osum, inv, ao); np.maximum.at(lmax, inv, al)
    q = np.argsort(-af, kind="stable"); _, first = np.unique(inv[q], return_index=True); sel = q[first]; sv = inv[sel]
    if len(sel) > spec["coarse_cap"]:
        k = np.lexsort((-af[sel], -lmax[sv]))[:spec["coarse_cap"]]; sel = sel[k]; sv = sv[k]
    o = np.argsort(uk[sv], kind="stable"); sel = sel[o]; sv = sv[o]
    NAV3R_MH["coarse"] = dict(points=ap[sel], colors=ac[sel], conf=af[sel], obs=osum[sv], last=lmax[sv])


def mh_protect_update(map_points, map_idx, prob, step):
    spec = NAV3R_MH["spec"]; prot = NAV3R_MH["protected"]
    valid = map_idx < len(map_points); k = _mh_vkeys(map_points[map_idx[valid]], 0.03); p = prob[valid]
    for key in k[p > spec["tau_keep"]].tolist():
        prot[key] = step
    for key in k[p < 0.5].tolist():
        prot.pop(key, None)
    if len(prot) > spec["budget"]:
        for key, _ in sorted(prot.items(), key=lambda t: t[1])[:len(prot) - spec["budget"]]:
            del prot[key]


class CumulativeZPlusM:
    def __init__(
        self,
        *,
        provider: Any,
        maximum_points: int,
        voxel_m: float,
        minimum_scale_matches: int,
        maximum_median_depth_error_m: float,
        maximum_p90_depth_error_m: float,
    ) -> None:
        self.provider = provider
        self.maximum_points = int(maximum_points)
        self.voxel_m = float(voxel_m)
        self.minimum_scale_matches = int(minimum_scale_matches)
        self.maximum_median_depth_error_m = float(maximum_median_depth_error_m)
        self.maximum_p90_depth_error_m = float(maximum_p90_depth_error_m)
        if min(
            self.maximum_median_depth_error_m,
            self.maximum_p90_depth_error_m,
        ) <= 0:
            raise ValueError("ZPlusM depth-error gates must be positive")
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0
        self.last_attempt_runtime: dict[str, Any] = {}

    def reset(self) -> None:
        # Stream3R keeps temporal state internally.  Reset it at every Habitat
        # episode boundary; otherwise later episodes would consume geometry
        # memory from a different HM3D scene.
        reset_provider = getattr(self.provider, "reset", None)
        if callable(reset_provider):
            reset_provider()
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0
        self.last_attempt_runtime = {}
        NAV3R_MH["pose"] = None; NAV3R_MH["protected"] = {}; NAV3R_MH["coarse"] = None; NAV3R_MH["prep_src"] = None; NAV3R_MH["prep_agent"] = None

    def reset_stream_session(self) -> None:
        """Reset temporal reconstruction state while retaining accepted points."""
        reset_provider = getattr(self.provider, "reset", None)
        if callable(reset_provider):
            reset_provider()

    @property
    def age(self) -> np.ndarray:
        if not len(self.last_observed_step):
            return np.empty((0,), dtype=np.float32)
        return (
            self.step - 1 - self.last_observed_step
        ).clip(min=0).astype(np.float32)

    def _merge(self, points: np.ndarray, colors: np.ndarray, confidence: np.ndarray) -> None:
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.uint8)
        confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
        if points.shape != (len(points), 3) or colors.shape != (len(points), 3):
            raise ValueError("Cumulative ZPlusM point/color arrays must be [N,3]")
        if confidence.shape != (len(points),):
            raise ValueError("Cumulative ZPlusM confidence must be aligned [N]")

        # One accepted reconstruction contributes at most one observation to a
        # voxel, regardless of how many neighbouring image pixels land there.
        # This makes the counter a temporal/multi-view statistic instead of a
        # local sampling-density proxy.
        if len(points):
            new_grid = np.floor(points / self.voxel_m).astype(np.int64)
            new_quality_order = np.argsort(-confidence, kind="stable")
            _, new_first = np.unique(
                new_grid[new_quality_order], axis=0, return_index=True
            )
            new_selected = new_quality_order[new_first]
            points = points[new_selected]
            colors = colors[new_selected]
            confidence = confidence[new_selected]

        if NAV3R_MH["spec"]["kind"] == "range" and len(points):
            _m = np.linalg.norm(points - NAV3R_MH["pose"][:3, 3], axis=1) <= NAV3R_MH["spec"]["r_int"]
            points, colors, confidence = points[_m], colors[_m], confidence[_m]
        new_count = np.ones(len(points), dtype=np.float32)
        new_last = np.full(len(points), self.step, dtype=np.int64)
        all_points = np.concatenate((self.points, points), axis=0)
        all_colors = np.concatenate((self.colors, colors), axis=0)
        all_confidence = np.concatenate((self.confidence, confidence), axis=0)
        all_count = np.concatenate((self.observation_count, new_count), axis=0)
        all_last = np.concatenate((self.last_observed_step, new_last), axis=0)
        if not len(all_points):
            self.step += 1
            return

        grid = np.floor(all_points / self.voxel_m).astype(np.int64)
        unique_grid, inverse = np.unique(grid, axis=0, return_inverse=True)
        observation_sum = np.zeros(len(unique_grid), dtype=np.float32)
        last_observed = np.full(len(unique_grid), -1, dtype=np.int64)
        np.add.at(observation_sum, inverse, all_count)
        np.maximum.at(last_observed, inverse, all_last)

        quality_order = np.argsort(-all_confidence, kind="stable")
        ordered_inverse = inverse[quality_order]
        _, first = np.unique(ordered_inverse, return_index=True)
        selected = quality_order[first]
        selected_voxel = inverse[selected]
        _mh = NAV3R_MH["spec"]
        self.maximum_points = max(int(self.maximum_points), int(_mh["cap"]))
        if len(selected) > int(_mh["cap"]):
            _c = all_confidence[selected]; _last = last_observed[selected_voxel]
            if _mh["kind"] in ("lru", "range", "twotier"):
                _order = np.lexsort((-_c, -_last))
            elif _mh["kind"] in ("nearest", "hybrid"):
                _p = all_points[selected].astype(np.float64); _pose = NAV3R_MH["pose"]
                _d = np.hypot(_p[:, 0] - float(_pose[0, 3]), _p[:, 2] - float(_pose[2, 3]))
                _order = np.lexsort((-_c, -_last, _d)) if _mh["kind"] == "nearest" else np.lexsort((-_c, (self.step - _last) + _mh["kappa"] * _d))
            elif _mh["kind"] == "protect":
                _uk = ((unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 0] << 42) | ((unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 1] << 21) | (unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 2]
                _prot = np.isin(_uk, np.fromiter(NAV3R_MH["protected"].keys(), np.int64, len(NAV3R_MH["protected"]))) if NAV3R_MH["protected"] else np.zeros(len(_uk), bool)
                _order = np.lexsort((-_c, -_last, ~_prot))
            if _mh["kind"] == "twotier":
                _ev = selected[_order[int(_mh["cap"]):]]
                _mh_coarse_merge(all_points[_ev], all_colors[_ev], all_confidence[_ev], observation_sum[inverse[_ev]], last_observed[inverse[_ev]])
            selected = selected[_order[:int(_mh["cap"])]]
            selected_voxel = inverse[selected]
        if len(selected) > self.maximum_points:
            _evict = os.environ.get("NAV3R_MEMORY_EVICT", "confidence").strip().lower()
            if _evict == "lru":
                # memory fix (2026-09-21): evict the least recently observed voxels first (confidence breaks ties)
                # so that recently seen low-confidence objects (tv / toilet / plant) survive once the map is full.
                _keep = np.lexsort((-all_confidence[selected], -last_observed[selected_voxel]))[: self.maximum_points]
            elif _evict == "confidence":
                _keep = np.argsort(-all_confidence[selected], kind="stable")[: self.maximum_points]
            else:
                raise ValueError(f"NAV3R_MEMORY_EVICT must be confidence|lru, got {_evict}")
            selected = selected[_keep]
            selected_voxel = inverse[selected]
        selected_grid = grid[selected]
        order = np.lexsort(
            (selected_grid[:, 2], selected_grid[:, 1], selected_grid[:, 0])
        )
        selected = selected[order]
        selected_voxel = selected_voxel[order]
        self.points = all_points[selected]
        self.colors = all_colors[selected]
        self.confidence = all_confidence[selected]
        self.observation_count = observation_sum[selected_voxel]
        self.last_observed_step = last_observed[selected_voxel]
        self.step += 1

    def update(
        self,
        images_rgb: np.ndarray,
        current_depth_m: np.ndarray,
        current_sensor_pose_c2w: np.ndarray,
        sensor_poses_c2w: np.ndarray,
        sensor_depths_m: np.ndarray,
        *,
        commit_point_map: bool = True,
    ) -> dict[str, Any]:
        # Known Habitat camera poses are not policy target information.  They
        # are required by the released ZPlusM provider for MVSplat bootstrap
        # hints and for projecting the accepted cumulative map into the next
        # frame.  Omitting them silently disables both mechanisms.
        result = self.provider.reconstruct(
            images_rgb,
            sensor_depths_m=np.asarray(sensor_depths_m, dtype=np.float32),
            sensor_poses_c2w=np.asarray(sensor_poses_c2w, dtype=np.float32),
            accumulated_points_world=self.points,
            accumulated_confidence=self.confidence,
        )
        self.last_attempt_runtime = dict(result["runtime"])
        points_camera = np.asarray(result["current_points_camera"], dtype=np.float32)
        confidence = np.asarray(result["current_confidence"], dtype=np.float32)
        if points_camera.shape[-1] != 3 or confidence.shape != points_camera.shape[:-1]:
            raise ValueError(
                f"zplusm point/confidence mismatch: {points_camera.shape}, {confidence.shape}"
            )
        height, width = points_camera.shape[:2]
        depth = cv2.resize(
            np.asarray(current_depth_m, dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        predicted_depth = points_camera[..., 2]
        finite = (
            np.isfinite(predicted_depth)
            & np.isfinite(depth)
            & np.isfinite(confidence)
            & (predicted_depth > 1.0e-4)
            & (depth > 0.05)
            & (depth < 5.0)
            & (confidence > 1.0e-5)
        )
        if finite.any():
            confidence_floor = float(np.percentile(confidence[finite], 50.0))
            scale_mask = finite & (confidence >= confidence_floor)
        else:
            scale_mask = finite
        scale_matches = int(scale_mask.sum())
        if scale_matches < self.minimum_scale_matches:
            raise ValueError(
                f"only {scale_matches} RGB-D/zplusm scale matches; need {self.minimum_scale_matches}"
            )
        predicted_matches = predicted_depth[scale_mask]
        depth_matches = depth[scale_mask]
        pair_valid = (
            np.isfinite(predicted_matches)
            & np.isfinite(depth_matches)
            & (predicted_matches > 1.0e-4)
        )
        predicted_matches = predicted_matches[pair_valid]
        depth_matches = depth_matches[pair_valid]
        ratios = depth_matches / predicted_matches
        ratio_valid = np.isfinite(ratios) & (ratios > 0.05) & (ratios < 20.0)
        ratios = ratios[ratio_valid]
        predicted_matches = predicted_matches[ratio_valid]
        depth_matches = depth_matches[ratio_valid]
        if len(ratios) < self.minimum_scale_matches:
            raise ValueError("insufficient finite zplusm metric-scale ratios")
        scale = float(np.median(ratios))
        scale_only_errors = np.abs(predicted_matches * scale - depth_matches)
        scale_only_errors = scale_only_errors[np.isfinite(scale_only_errors)]
        scale_only_median_depth_error_m = float(np.median(scale_only_errors))
        scale_only_p90_depth_error_m = float(
            np.percentile(scale_only_errors, 90.0)
        )

        # Monocular point/depth heads can retain a small camera-axis offset
        # after global scale recovery.  Fit one robust affine depth calibration
        # from the permitted current RGB-D observation, then rescale each ray
        # coherently.  This is a fixed sensor-calibration rule, not a goal- or
        # episode-dependent model choice.  Fall back to scale-only when the
        # affine system is degenerate or does not improve the robust P90 error.
        calibration_kind = "scale_only"
        depth_scale = scale
        depth_offset = 0.0
        if len(predicted_matches) >= self.minimum_scale_matches:
            low_ratio, high_ratio = np.percentile(ratios, [10.0, 90.0])
            affine_inliers = (ratios >= low_ratio) & (ratios <= high_ratio)
            x = predicted_matches[affine_inliers].astype(np.float64)
            y = depth_matches[affine_inliers].astype(np.float64)
            if len(x) >= self.minimum_scale_matches and float(np.std(x)) > 1.0e-4:
                design = np.stack((x, np.ones_like(x)), axis=1)
                coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
                candidate_scale = float(coefficients[0])
                candidate_offset = float(coefficients[1])
                if (
                    math.isfinite(candidate_scale)
                    and math.isfinite(candidate_offset)
                    and 0.05 < candidate_scale < 20.0
                    and -2.0 < candidate_offset < 2.0
                ):
                    candidate_errors = np.abs(
                        predicted_matches * candidate_scale
                        + candidate_offset
                        - depth_matches
                    )
                    candidate_p90 = float(np.percentile(candidate_errors, 90.0))
                    if candidate_p90 < scale_only_p90_depth_error_m:
                        calibration_kind = "robust_affine_depth"
                        depth_scale = candidate_scale
                        depth_offset = candidate_offset
        depth_errors = np.abs(
            predicted_matches * depth_scale + depth_offset - depth_matches
        )
        depth_errors = depth_errors[np.isfinite(depth_errors)]
        if len(depth_errors) < self.minimum_scale_matches:
            raise ValueError("insufficient finite zplusm metric depth residuals")
        median_depth_error_m = float(np.median(depth_errors))
        p90_depth_error_m = float(np.percentile(depth_errors, 90.0))
        self.last_attempt_runtime.update(
            {
                "rgbd_scale": scale,
                "rgbd_depth_calibration": calibration_kind,
                "rgbd_depth_scale": depth_scale,
                "rgbd_depth_offset_m": depth_offset,
                "scale_only_metric_depth_error_median_m": (
                    scale_only_median_depth_error_m
                ),
                "scale_only_metric_depth_error_p90_m": (
                    scale_only_p90_depth_error_m
                ),
                "scale_match_count": scale_matches,
                "metric_depth_error_median_m": median_depth_error_m,
                "metric_depth_error_p90_m": p90_depth_error_m,
                "metric_depth_error_gate_m": {
                    "median": self.maximum_median_depth_error_m,
                    "p90": self.maximum_p90_depth_error_m,
                },
            }
        )
        if (
            median_depth_error_m > self.maximum_median_depth_error_m
            or p90_depth_error_m > self.maximum_p90_depth_error_m
        ):
            raise ValueError(
                "zplusm RGB-D metric residual gate failed: "
                f"median={median_depth_error_m:.6f} m, "
                f"p90={p90_depth_error_m:.6f} m"
            )
        flat_camera = points_camera.reshape(-1, 3)
        flat_depth = flat_camera[:, 2]
        calibrated_depth = flat_depth * depth_scale + depth_offset
        ray_scale = np.divide(
            calibrated_depth,
            flat_depth,
            out=np.full_like(flat_depth, np.nan, dtype=np.float32),
            where=np.abs(flat_depth) > 1.0e-6,
        )
        metric_camera = flat_camera * ray_scale[:, None]
        valid = finite.reshape(-1)
        metric_camera = metric_camera[valid]
        conf = confidence.reshape(-1)[valid]
        current_rgb = cv2.resize(
            np.asarray(images_rgb[-1], dtype=np.uint8),
            (width, height),
            interpolation=cv2.INTER_AREA,
        ).reshape(-1, 3)[valid]
        # zplusm exports OpenCV camera axes (+x right, +y down, +z forward).
        # Habitat uses OpenGL camera axes (+x right, +y up, -z forward).
        points_gl = np.stack(
            (metric_camera[:, 0], -metric_camera[:, 1], -metric_camera[:, 2]),
            axis=1,
        )
        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        points_world = points_gl @ pose[:3, :3].T + pose[:3, 3]
        finite_world = np.isfinite(points_world).all(axis=1) & np.isfinite(conf)
        NAV3R_MH["pose"] = pose.copy()
        if commit_point_map:
            self._merge(
                points_world[finite_world],
                current_rgb[finite_world],
                conf[finite_world],
            )
        return {
            **result["runtime"],
            "rgbd_scale": scale,
            "rgbd_depth_calibration": calibration_kind,
            "rgbd_depth_scale": depth_scale,
            "rgbd_depth_offset_m": depth_offset,
            "scale_only_metric_depth_error_median_m": (
                scale_only_median_depth_error_m
            ),
            "scale_only_metric_depth_error_p90_m": scale_only_p90_depth_error_m,
            "scale_match_count": scale_matches,
            "metric_depth_error_median_m": median_depth_error_m,
            "metric_depth_error_p90_m": p90_depth_error_m,
            "metric_depth_error_gate_m": {
                "median": self.maximum_median_depth_error_m,
                "p90": self.maximum_p90_depth_error_m,
            },
            "window_points": int(finite_world.sum()),
            "cumulative_points": int(len(self.points)),
            "point_map_commit_requested": bool(commit_point_map),
        }


class CumulativeRawRGBD:
    """Deterministic online Habitat RGB-D point accumulation control."""

    def __init__(
        self,
        *,
        maximum_points: int,
        voxel_m: float,
        sensor_hfov_degrees: float,
        pixel_stride: int = 2,
    ) -> None:
        if maximum_points < 1 or voxel_m <= 0 or pixel_stride < 1:
            raise ValueError("raw RGB-D accumulation settings must be positive")
        self.maximum_points = int(maximum_points)
        self.voxel_m = float(voxel_m)
        self.sensor_hfov_degrees = float(sensor_hfov_degrees)
        self.pixel_stride = int(pixel_stride)
        self.reset()

    def reset(self) -> None:
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0
        self.last_attempt_runtime: dict[str, Any] = {}
        NAV3R_MH["protected"] = {}; NAV3R_MH["prep_src"] = None; NAV3R_MH["prep_agent"] = None  # PAPER ABLATION abl_raw: reset policy state

    def reset_stream_session(self) -> None:
        # Raw RGB-D has no hidden recurrent reconstruction state.
        return None

    @property
    def age(self) -> np.ndarray:
        if not len(self.last_observed_step):
            return np.empty((0,), dtype=np.float32)
        return (
            self.step - 1 - self.last_observed_step
        ).clip(min=0).astype(np.float32)

    def _merge(self, points: np.ndarray, colors: np.ndarray) -> None:
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.uint8)
        if len(points):
            new_grid = np.floor(points / self.voxel_m).astype(np.int64)
            reverse_new = np.arange(len(points) - 1, -1, -1)
            _, first_new = np.unique(
                new_grid[reverse_new], axis=0, return_index=True
            )
            new_selected = reverse_new[first_new]
            points = points[new_selected]
            colors = colors[new_selected]
        new_count = np.ones(len(points), dtype=np.float32)
        new_last = np.full(len(points), self.step, dtype=np.int64)
        all_points = np.concatenate((self.points, points), axis=0)
        all_colors = np.concatenate((self.colors, colors), axis=0)
        all_count = np.concatenate((self.observation_count, new_count), axis=0)
        all_last = np.concatenate((self.last_observed_step, new_last), axis=0)
        if not len(all_points):
            self.step += 1
            return
        grid = np.floor(all_points / self.voxel_m).astype(np.int64)
        unique_grid, inverse = np.unique(grid, axis=0, return_inverse=True)
        observation_sum = np.zeros(len(unique_grid), dtype=np.float32)
        last_observed = np.full(len(unique_grid), -1, dtype=np.int64)
        np.add.at(observation_sum, inverse, all_count)
        np.maximum.at(last_observed, inverse, all_last)
        # Keep the most recent observation in each voxel without looking at a
        # target, label, or navigation metric.
        reverse = np.arange(len(all_points) - 1, -1, -1)
        _, first = np.unique(grid[reverse], axis=0, return_index=True)
        selected = reverse[first]
        selected_voxel = inverse[selected]
        selected_grid = grid[selected]
        order = np.lexsort(
            (selected_grid[:, 2], selected_grid[:, 1], selected_grid[:, 0])
        )
        selected = selected[order]
        selected_voxel = selected_voxel[order]
        if len(selected) > self.maximum_points:
            # PAPER ABLATION abl_raw: the raw Habitat RGB-D map uses the SAME memory policy as the reconstruction map
            # (mh_policy_patch: protected voxels first, then most recently observed), not lexicographic subsampling.
            _mh = NAV3R_MH["spec"]; _last = last_observed[selected_voxel]
            if _mh["kind"] == "protect" and NAV3R_MH["protected"]:
                _ug = unique_grid[selected_voxel].astype(np.int64) + _MH_OFF
                _uk = (_ug[:, 0] << 42) | (_ug[:, 1] << 21) | _ug[:, 2]
                _prot = np.isin(_uk, np.fromiter(NAV3R_MH["protected"].keys(), np.int64, len(NAV3R_MH["protected"])))
            else:
                _prot = np.zeros(len(selected), bool)
            keep = np.sort(np.lexsort((-_last, ~_prot))[: self.maximum_points])
            selected = selected[keep]
            selected_voxel = selected_voxel[keep]
        self.points = all_points[selected]
        self.colors = all_colors[selected]
        self.confidence = np.ones(len(selected), dtype=np.float32)
        self.observation_count = observation_sum[selected_voxel]
        self.last_observed_step = last_observed[selected_voxel]
        self.step += 1

    def update(
        self,
        images_rgb: np.ndarray,
        current_depth_m: np.ndarray,
        current_sensor_pose_c2w: np.ndarray,
        sensor_poses_c2w: np.ndarray,
        sensor_depths_m: np.ndarray,
        *,
        commit_point_map: bool = True,
    ) -> dict[str, Any]:
        del sensor_poses_c2w, sensor_depths_m
        depth = np.asarray(current_depth_m, dtype=np.float32)
        if depth.ndim != 2:
            raise ValueError("raw Habitat depth must be one HxW image")
        height, width = depth.shape
        rgb = cv2.resize(
            np.asarray(images_rgb[-1], dtype=np.uint8),
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
        rows = np.arange(0, height, self.pixel_stride, dtype=np.int64)
        columns = np.arange(0, width, self.pixel_stride, dtype=np.int64)
        yy, xx = np.meshgrid(rows, columns, indexing="ij")
        sampled_depth = depth[yy, xx]
        valid = (
            np.isfinite(sampled_depth)
            & (sampled_depth >= 0.5)
            & (sampled_depth <= 5.0)
        )
        if not bool(valid.any()):
            raise ValueError("raw RGB-D observation has no valid depth pixels")
        focal = (0.5 * width) / math.tan(
            math.radians(self.sensor_hfov_degrees) * 0.5
        )
        z = sampled_depth[valid]
        x = (xx[valid].astype(np.float32) - (width - 1) * 0.5) * z / focal
        y = (yy[valid].astype(np.float32) - (height - 1) * 0.5) * z / focal
        points_gl = np.stack((x, -y, -z), axis=1)
        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("raw RGB-D sensor pose must be one finite 4x4 matrix")
        points_world = points_gl @ pose[:3, :3].T + pose[:3, 3]
        colors = rgb[yy[valid], xx[valid]]
        finite = np.isfinite(points_world).all(axis=1)
        if commit_point_map:
            self._merge(points_world[finite], colors[finite])
        self.last_attempt_runtime = {
            "point_source_mode": "raw_habitat_rgbd_accumulation",
            "raw_rgbd_pixel_stride": self.pixel_stride,
            "raw_rgbd_valid_sampled_pixels": int(finite.sum()),
            "window_points": int(finite.sum()),
            "cumulative_points": int(len(self.points)),
            "point_map_commit_requested": bool(commit_point_map),
        }
        return dict(self.last_attempt_runtime)


def main() -> None:
    args = parse_args()
    for name, value in (
        ("candidate", args.v166_deployment_candidate_multiplier),
        ("type", args.v166_deployment_type_multiplier),
    ):
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"v166 deployment {name} multiplier must be in [0, 1]")
    if args.maximum_training_cache_decisions < 0:
        raise ValueError("--maximum-training-cache-decisions must be non-negative")
    if not 0.0 < float(args.sensor_hfov_degrees) < 180.0:
        raise ValueError("sensor HFOV must be between 0 and 180 degrees")
    os.environ["MTU3D_SENSOR_HFOV_DEGREES"] = str(float(args.sensor_hfov_degrees))
    point_policy_capture = bool(
        args.allow_v171_on_policy_training_capture
        or args.allow_v177_bounded_source_training_capture
    )
    if point_policy_capture and not args.capture_training_cache:
        raise ValueError("point-policy on-policy capture requires training-cache capture")
    if (
        args.allow_v171_on_policy_training_capture
        and args.allow_v177_bounded_source_training_capture
    ):
        raise ValueError("v171 and v177 capture modes are mutually exclusive")
    if args.capture_training_cache:
        if point_policy_capture:
            if not (
                args.policy == "nav3r_zplusm_mtu3d"
                and args.task_adapter is not None
            ):
                raise ValueError(
                    "point-policy capture requires the Nav3R policy and shared task adapter"
                )
        elif args.policy != "mtu3d_baseline":
            raise ValueError(
                "causal training capture requires the frozen MTU3D baseline unless "
                "the explicit v171 on-policy flag is supplied"
            )
    if args.policy == "mtu3d_baseline" and args.candidate_local_control_mode != "none":
        raise ValueError("candidate-local controls require the Nav3R point policy")
    if (
        args.allow_cpl_no_point_baseline_abstention
        and args.policy != "nav3r_zplusm_mtu3d"
    ):
        raise ValueError(
            "cpl no-point baseline abstention is valid only for the Nav3R point policy"
        )
    if args.allow_v182b_bare_adapter and (
        args.policy != "nav3r_zplusm_mtu3d" or args.task_adapter is not None
    ):
        raise ValueError(
            "--allow-v182b-bare-adapter is valid only for the Nav3R point policy "
            "without --task-adapter"
        )
    if args.v182b_pipeline_smoke_only and not args.allow_v182b_bare_adapter:
        raise ValueError(
            "--v182b-pipeline-smoke-only requires --allow-v182b-bare-adapter"
        )
    if args.allow_v182b_exploratory_provenance and not args.allow_v182b_bare_adapter:
        raise ValueError(
            "--allow-v182b-exploratory-provenance requires --allow-v182b-bare-adapter"
        )
    if args.capture_training_cache and args.candidate_local_control_mode != "none":
        raise ValueError("training cache capture forbids online point controls")
    if (
        args.capture_training_cache
        and args.task_adapter is not None
        and not point_policy_capture
    ):
        raise ValueError("raw causal training-cache capture forbids a task adapter")
    if args.shared_counterfactual_audit_v152 and not (
        args.policy == "nav3r_zplusm_mtu3d"
        and args.candidate_local_control_mode == "none"
    ):
        raise ValueError(
            "v152 shared counterfactual audit requires the unmodified "
            "Nav3R current-scene point arm"
        )
    wrong_scene_mode = args.candidate_local_control_mode.startswith("wrong_scene_")
    if wrong_scene_mode and args.wrong_scene_bank is None:
        raise ValueError("wrong-scene online controls require --wrong-scene-bank")
    if not wrong_scene_mode and args.wrong_scene_bank is not None:
        raise ValueError("--wrong-scene-bank is valid only for wrong_scene_1/2/3")
    root = args.root.resolve()
    mtu3d_root = args.mtu3d_root.resolve()
    for path in (
        root,
        mtu3d_root,
        args.stage1_checkpoint,
        args.stage2_checkpoint,
        args.sonata_checkpoint,
        args.adapter,
        args.fastsam_checkpoint,
        args.sonata_source,
        args.fastsam_source_parent,
        args.zplusm_weights,
        args.mvsplat_checkpoint,
        args.mvsplat_config,
        *([args.task_adapter] if args.task_adapter is not None else []),
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    for path in (
        str(root),
        str(mtu3d_root),
        str(mtu3d_root / "hm3d-online"),
        str(args.sonata_source.resolve()),
        str(args.fastsam_source_parent.resolve()),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(mtu3d_root / "hm3d-online")

    from data_utils import PQ3DModel
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        MTU3DPTV3System,
        configure_frozen_adapter_training,
        load_original_mtu3d_checkpoint,
        transform_mtu3d_hm3d_locations_to_agent_frame,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory import (
        MTU3DPTV3CandidateMemorySystem,
        configure_frozen_candidate_memory_training,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v32 import (
        MTU3DPTV3CandidateMemoryV32System,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v33 import (
        MTU3DPTV3CandidateMemoryV33System,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_memory_v34 import (
        MTU3DPTV3CandidateMemoryV34System,
    )
    from nav3r.integration.mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
        MTU3DPTV3PretrainedRankerFusionV44System,
        V44_ADAPTER_SCHEMA,
        configure_frozen_v44_training,
        load_embedded_frozen_v43_ranker,
    )
    from nav3r.integration.objectnav_shared_counterfactual_v152 import (
        build_shared_counterfactual_audit,
    )
    from nav3r.integration.mtu3d_ptv3_advantage_query_fusion_v152 import (
        MTU3DPTV3AdvantageQueryFusionV152System,
        V152_ADAPTER_SCHEMA,
        V152_GATE_FEATURES,
        configure_frozen_v152_training,
    )
    from nav3r.integration.mtu3d_ptv3_joint_action_fusion_v166 import (
        MTU3DPTV3JointActionFusionV166System,
        V166_ADAPTER_SCHEMA,
        configure_frozen_v166_training,
    )
    from nav3r.integration.mtu3d_ptv3_early_token_srt_v170 import (
        MTU3DPTV3EarlyTokenSRTV170System,
        V170_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_early_token_ground_v171 import (
        MTU3DPTV3EarlyTokenGroundV171System,
        V171_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_onpolicy_trust_v172 import (
        MTU3DPTV3OnPolicyTrustV172System,
        V172_ADAPTER_SCHEMA,
        configure_frozen_v172_training,
        load_frozen_v171_early_token_source,
    )
    from nav3r.integration.mtu3d_ptv3_early_quality_gate_v178 import (
        MTU3DPTV3EarlyQualityGroundV178System,
        V178_ADAPTER_SCHEMA,
    )
    from nav3r.integration.mtu3d_ptv3_layer34_quality_gate_v182 import (
        MTU3DPTV3Layer34QualityV182System,
        V182_ADAPTER_SCHEMA,
        V182_SOURCE_SCHEMA,
        configure_v182_gate_training,
        load_frozen_v182_source,
    )
    from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
        apply_v183_active_class_safe_arbitration,
        validate_v183_mechanism_report,
    )
    from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (
        validate_v182b_bare_mechanism_report,
        validate_v182b_bare_training_report,
    )
    from nav3r.integration.mtu3d_ptv3_geometric_shell_fusion_v159 import (
        load_embedded_frozen_v140_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_confidence_logit_fusion_v105 import (
        MTU3DPTV3ConfidenceLogitFusionV105System,
        V105_ADAPTER_SCHEMA,
        configure_frozen_v105_training,
        load_embedded_frozen_v102_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_calibrated_confidence_logit_fusion_v108 import (
        MTU3DPTV3CalibratedConfidenceLogitFusionV108System,
        V108_ADAPTER_SCHEMA,
        V108_MAX_ABS_LOGIT_SCALE,
        configure_frozen_v108_training,
    )
    from nav3r.integration.mtu3d_ptv3_instruction_ranker_fusion_v60 import (
        MTU3DPTV3InstructionRankerFusionV60System,
        V60_ADAPTER_SCHEMA,
        configure_frozen_v60_training,
        load_embedded_frozen_v59_ranker,
    )
    from nav3r.integration.mtu3d_ptv3_candidate_logit_residual import (
        MTU3DPTV3CandidateLogitResidualSystem,
    )
    from nav3r.integration.mtu3d_frozen_task_adapter import (
        load_frozen_mtu3d_task_adapter,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package

    device = torch.device("cuda:0")
    wrong_scene_bank_rows = (
        load_wrong_scene_bank(args.wrong_scene_bank.resolve())
        if args.wrong_scene_bank is not None
        else []
    )
    legacy_expected = {
        "point_token_count": 256,
        "global_semantic_bottleneck_size": 64,
        "point_memory_append_enabled": False,
        "global_semantic_ground_only": True,
        "global_semantic_residual_enabled": True,
        "spatial_residual_enabled": False,
        "stage2_coordinate_frame": "official_world",
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
    }
    adapter_payload: dict[str, Any] = {}
    observed = None
    calibration: dict[str, Any] = {}
    adapter_kind: str | None = None
    embedded_v44_ranker = None
    embedded_v60_ranker = None
    embedded_v105_ranker = None
    embedded_v108_ranker = None
    embedded_v152_ranker = None
    embedded_v166_ranker = None
    v152_runtime_acceptance: dict[str, Any] | None = None
    v166_runtime_acceptance: dict[str, Any] | None = None
    v170_runtime_acceptance: dict[str, Any] | None = None
    v171_runtime_acceptance: dict[str, Any] | None = None
    v172_runtime_acceptance: dict[str, Any] | None = None
    v178_runtime_acceptance: dict[str, Any] | None = None
    v182_runtime_acceptance: dict[str, Any] | None = None
    v183_runtime_acceptance: dict[str, Any] | None = None
    v173_runtime_acceptance: dict[str, Any] | None = None
    if args.policy == "nav3r_zplusm_mtu3d":
        adapter_payload = torch.load(
            args.adapter, map_location="cpu", weights_only=True
        )
        adapter_schema = adapter_payload.get("schema")
        if adapter_schema == V60_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v60"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v60_ranker = load_embedded_frozen_v59_ranker(frozen_ranker)
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "architecture": (
                    "frozen_pretrained_v59_instruction_candidate_token_context_"
                    "rank32_bridge_after_layer3_before_layer4_v60"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "insertion_count_per_forward": 1,
                "bridge_rank": 32,
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_frozen": True,
                "instruction_conditioning_source": (
                    "same_forward_frozen_mtu3d_prompt_tokens"
                ),
                "second_language_model_used": False,
                "candidate_local_token_context_used": True,
                "global_scene_pool_used": False,
                "point_tokens_appended_to_mtu3d_mv": False,
                "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "zero_gate_exact_frozen_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(
                    f"v60 instruction-ranker bridge architecture drift: {drift}"
                )
            if observed.get("ranker_audit") != frozen_ranker.get("model_audit"):
                raise RuntimeError("v60 embedded ranker audit identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v60 lacks its frozen shared task-adapter identity")
        elif adapter_schema == V152_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v152"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v152_ranker = load_embedded_frozen_v102_ranker(frozen_ranker)
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "schema": V152_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_v102_candidate_context_conservative_advantage_gate_"
                    "after_layer3_before_layer4_v152"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "insertion_count_per_forward": 1,
                "hidden_size": 768,
                "bridge_rank": 32,
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_frozen": True,
                "candidate_local_context_used": True,
                "global_scene_pool_used": False,
                "same_forward_frozen_mtu3d_logits_gate_features": True,
                "gate_features": list(V152_GATE_FEATURES),
                "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "zero_gate_exact_frozen_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v152 advantage-query architecture drift: {drift}")
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v152 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v152 Sonata checkpoint identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v152 lacks its frozen shared task-adapter identity")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError("v152 deployment requires its immutable training report")
            v152_report = json.loads(
                args.adapter_report.read_text(encoding="utf-8")
            )
            v152_runtime_acceptance = validate_v152_training_report(
                v152_report,
                adapter_sha256=sha256_file(args.adapter),
            )
        elif adapter_schema == V166_ADAPTER_SCHEMA:
            if not args.allow_v166_exploratory_oof:
                raise RuntimeError(
                    "v166 did not clear its aggregate +1pp gate; deployment "
                    "requires --allow-v166-exploratory-oof and is restricted "
                    "to official-train external-fold pilot scenes"
                )
            adapter_kind = "candidate_local_v166"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v166_ranker = load_embedded_frozen_v140_ranker(
                frozen_ranker
            )
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "schema": V166_ADAPTER_SCHEMA,
                "architecture": (
                    "mtu3d_candidate_query_to_local_ptv3_feature_x_geometry_"
                    "cross_attention_plus_v140_ground_and_type_joint_residual_v166"
                ),
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_geometry_subset_jointly_trainable": True,
                "v140_final_ground_logits_used": True,
                "v140_geometry_score_residual_used": True,
                "v140_type_logits_used_for_deployment": True,
                "mtu3d_candidate_query_features_used": True,
                "candidate_local_ptv3_tokens_cross_attended": True,
                "ptv3_feature_x_relative_geometry_value_path": True,
                "per_candidate_features_preserved": True,
                "global_scene_pool_used": False,
                "mtu3d_ground_logits_modified": True,
                "mtu3d_decision_logits_modified_after_forced_scan": True,
                "online_candidate_class_rule": (
                    "official_hm3d_online_forced_frontier_through_index3_then_"
                    "decision_probability_with_candidate_availability"
                ),
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "zero_scale_exact_frozen_baseline": True,
                "goal_coordinates_used": False,
                "query_dim": 768,
                "hidden_rank": 64,
                "geometry_rank": 8,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v166 joint-action architecture drift: {drift}")
            if observed.get("ranker_audit") != frozen_ranker.get("model_audit"):
                raise RuntimeError("v166 embedded v140 ranker audit identity drift")
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v166 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v166 Sonata checkpoint identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v166 lacks its frozen shared task-adapter identity")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError(
                    "v166 exploratory deployment requires its immutable "
                    "fold training report"
                )
            v166_report = json.loads(
                args.adapter_report.read_text(encoding="utf-8")
            )
            v166_runtime_acceptance = validate_v166_training_report(
                v166_report,
                adapter_sha256=sha256_file(args.adapter),
            )
        elif adapter_schema in {V170_ADAPTER_SCHEMA, V173_ADAPTER_SCHEMA}:
            adapter_kind = (
                "candidate_local_v170"
                if adapter_schema == V170_ADAPTER_SCHEMA
                else "candidate_local_v173"
            )
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "schema": V170_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_owned_highres_ptv3_tokens_inside_early_mtu3d_srt"
                ),
                "injection_stage": (
                    "after_prompt_cross_attention_before_spatial_"
                    "self_attention_and_ffn"
                ),
                "zero_based_injection_layers": [0, 1, 2],
                "human_injection_layers": [1, 2, 3],
                "frozen_digest_layer": 4,
                "candidate_ownership_mask": (
                    "each_query_reads_only_its_bound_64_local_points"
                ),
                "tokens_per_candidate": 64,
                "metric_shells_m": [
                    [0.0, 0.5, 24],
                    [0.5, 1.5, 24],
                    [1.5, 3.0, 16],
                ],
                "global_point_pool_used": False,
                "post_logit_residual_used": False,
                "point_tokens_appended_to_global_mv": False,
                "qkvo_base_source": (
                    "immutable_same_layer_mtu3d_mv_cross_attention"
                ),
                "lora_rank": 8,
                "lora_alpha": 8.0,
                "ptv3_is_only_attention_value_source": True,
                "same_source_semantics_geometry_quality_are_key_or_gate_only": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(
                    f"{adapter_kind} early-token SRT architecture drift: {drift}"
                )
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError(
                    f"{adapter_kind} MTU3D stage-2 checkpoint identity drift"
                )
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError(f"{adapter_kind} Sonata checkpoint identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError(
                    f"{adapter_kind} lacks its frozen shared task-adapter identity"
                )
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError(
                    f"{adapter_kind} deployment requires its immutable training report"
                )
            early_report = json.loads(
                args.adapter_report.read_text(encoding="utf-8")
            )
            if adapter_kind == "candidate_local_v170":
                if (
                    args.v170_fast_aggregate_report is None
                    or not args.v170_fast_aggregate_report.is_file()
                ):
                    raise RuntimeError(
                        "v170 deployment requires its passed three-seed fast aggregate"
                    )
                v170_aggregate = json.loads(
                    args.v170_fast_aggregate_report.read_text(encoding="utf-8")
                )
                v170_runtime_acceptance = validate_v170_training_report(
                    early_report,
                    adapter_sha256=sha256_file(args.adapter),
                    aggregate=v170_aggregate,
                )
            else:
                if args.task != "vlnce":
                    raise RuntimeError("v173 is restricted to VLN-CE")
                if args.v170_fast_aggregate_report is not None:
                    raise RuntimeError("v173 must not consume an ObjectNav aggregate")
                v173_runtime_acceptance = validate_v173_training_report(
                    early_report,
                    adapter_sha256=sha256_file(args.adapter),
                )
        elif adapter_schema == V171_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v171"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "schema": V171_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_owned_highres_ptv3_tokens_inside_early_mtu3d_srt_"
                    "with_exact_frozen_decision_logits"
                ),
                "injection_stage": (
                    "after_prompt_cross_attention_before_spatial_"
                    "self_attention_and_ffn"
                ),
                "zero_based_injection_layers": [0, 1, 2],
                "human_injection_layers": [1, 2, 3],
                "tokens_per_candidate": 64,
                "global_point_pool_used": False,
                "post_logit_residual_used": False,
                "point_tokens_appended_to_global_mv": False,
                "lora_rank": 8,
                "lora_alpha": 8.0,
                "ptv3_is_only_attention_value_source": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "point_branch_scope": "ground_candidate_ranking_only",
                "decision_logits_source": (
                    "same_forward_frozen_mtu3d_plus_shared_task_baseline"
                ),
                "decision_logits_exact_baseline": True,
                "decision_loss_trains_point_branch": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v171 early-token ground architecture drift: {drift}")
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v171 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v171 Sonata checkpoint identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v171 lacks its frozen shared task-adapter identity")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError("v171 deployment requires its immutable report")
            if (
                args.v171_fast_aggregate_report is None
                or not args.v171_fast_aggregate_report.is_file()
            ):
                raise RuntimeError("v171 deployment requires its passed aggregate")
            v171_runtime_acceptance = validate_v171_training_report(
                json.loads(args.adapter_report.read_text(encoding="utf-8")),
                adapter_sha256=sha256_file(args.adapter),
                aggregate=json.loads(
                    args.v171_fast_aggregate_report.read_text(encoding="utf-8")
                ),
            )
        elif adapter_schema == V172_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v172"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "schema": V172_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_v171_early_ptv3_tokens_with_onpolicy_hard_"
                    "abstention_and_margin_bounded_trust_region"
                ),
                "injection_stage": (
                    "after_prompt_cross_attention_before_spatial_"
                    "self_attention_and_ffn"
                ),
                "zero_based_injection_layers": [0, 1, 2],
                "tokens_per_candidate": 64,
                "global_point_pool_used": False,
                "v171_early_token_source_frozen": True,
                "training_state_distribution": (
                    "frozen_v171_onpolicy_official_hm3d_train"
                ),
                "decision_level_hard_abstention": True,
                "active_candidate_class_only": True,
                "post_logit_residual_used": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "decision_logits_exact_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v172 on-policy trust architecture drift: {drift}")
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v172 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v172 Sonata checkpoint identity drift")
            embedded_source = adapter_payload.get(
                "frozen_v171_early_token_source"
            ) or {}
            if not (
                embedded_source.get("schema") == V171_ADAPTER_SCHEMA
                and embedded_source.get("source_adapter_sha256")
                == adapter_payload.get("v172_frozen_v171_source_adapter_sha256")
                and isinstance(embedded_source.get("state_dict"), Mapping)
            ):
                raise RuntimeError("v172 embedded frozen v171 source is incomplete")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError("v172 deployment requires its immutable report")
            v172_report = json.loads(
                args.adapter_report.read_text(encoding="utf-8")
            )
            if args.allow_v175_bounded_source_pilot:
                if args.v172_aggregate_report is not None:
                    raise RuntimeError("v175 pilot forbids a v172 aggregate")
                v172_runtime_acceptance = validate_v175_bounded_source_pilot_report(
                    v172_report, adapter_sha256=sha256_file(args.adapter)
                )
            elif args.allow_v177_bounded_source_training_capture:
                if args.v172_aggregate_report is not None:
                    raise RuntimeError("v177 capture forbids a v172 aggregate")
                v172_runtime_acceptance = validate_v177_bounded_source_capture_report(
                    v172_report, adapter_sha256=sha256_file(args.adapter)
                )
            else:
                if (
                    args.v172_aggregate_report is None
                    or not args.v172_aggregate_report.is_file()
                ):
                    raise RuntimeError("v172 deployment requires its passed aggregate")
                v172_runtime_acceptance = validate_v172_training_report(
                    v172_report,
                    adapter_sha256=sha256_file(args.adapter),
                    aggregate=json.loads(
                        args.v172_aggregate_report.read_text(encoding="utf-8")
                    ),
                )
        elif adapter_schema == V178_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v178"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "schema": V178_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_relative_quality_gated_highres_ptv3_tokens_"
                    "inside_early_mtu3d_srt"
                ),
                "injection_stage": (
                    "after_prompt_cross_attention_before_spatial_"
                    "self_attention_and_ffn"
                ),
                "zero_based_injection_layers": [0, 1, 2],
                "human_injection_layers": [1, 2, 3],
                "tokens_per_candidate": 64,
                "global_point_pool_used": False,
                "post_logit_residual_used": False,
                "point_tokens_appended_to_global_mv": False,
                "lora_rank": 8,
                "lora_alpha": 8.0,
                "ptv3_is_only_attention_value_source": True,
                "ptv3_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "point_branch_scope": "ground_candidate_ranking_only",
                "decision_logits_exact_baseline": True,
                "candidate_level_hard_abstention": True,
                "closed_candidate_exact_frozen_baseline": True,
                "raw_path_is_unchanged_v171_source": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v178 early-quality architecture drift: {drift}")
            if adapter_payload.get(
                "mtu3d_stage2_checkpoint_sha256"
            ) != sha256_file(args.stage2_checkpoint):
                raise RuntimeError("v178 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v178 Sonata checkpoint identity drift")
            if not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v178 lacks its frozen shared task-adapter identity")
            initial_source = adapter_payload.get(
                "v178_initial_v171_early_token_source"
            ) or {}
            if not (
                initial_source.get("schema") == V171_ADAPTER_SCHEMA
                and isinstance(initial_source.get("state_dict"), Mapping)
                and initial_source.get("source_v172_adapter_sha256")
                == adapter_payload.get("v178_bounded_source_adapter_sha256")
            ):
                raise RuntimeError("v178 initial v171 source provenance is incomplete")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError("v178 deployment requires its immutable report")
            if (
                args.v178_aggregate_report is None
                or not args.v178_aggregate_report.is_file()
            ):
                raise RuntimeError("v178 deployment requires its passed aggregate")
            v178_runtime_acceptance = validate_v178_training_report(
                json.loads(args.adapter_report.read_text(encoding="utf-8")),
                adapter_sha256=sha256_file(args.adapter),
                aggregate=json.loads(
                    args.v178_aggregate_report.read_text(encoding="utf-8")
                ),
            )
        elif adapter_schema == V182_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v182"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "schema": V182_ADAPTER_SCHEMA,
                "architecture": (
                    "candidate_conditioned_highres_ptv3_memory_once_after_"
                    "mtu3d_layer3_before_frozen_layer4_quality_gated_v182"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_count_per_forward": 1,
                "point_feature_dim": 1088,
                "hidden_size": 768,
                "semantic_feature_dim": 768,
                "shell_count": 3,
                "attention_rank": 64,
                "lora_rank": 8,
                "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder": True,
                "candidate_query_and_same_forward_goal_condition_attention": True,
                "attention_value_source": "frozen_ptv3_backbone_only_bias_free",
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "global_point_pool_used": False,
                "frozen_layer4_and_original_heads_consume_update": True,
                "source_and_quality_trained_in_separate_phases": True,
                "quality_gate_uses_candidate_query_and_source_delta": True,
                "quality_gate_zero_initialized": True,
                "quality_gate_formula": (
                    "tanh(candidate_score)*Q_recon*has_local_ptv3"
                ),
                "closed_gate_exact_point_free_baseline": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v182 layer3->4 architecture drift: {drift}")
            if adapter_payload.get(
                "mtu3d_stage2_checkpoint_sha256"
            ) != sha256_file(args.stage2_checkpoint):
                raise RuntimeError("v182 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v182 Sonata checkpoint identity drift")
            if args.allow_v182b_bare_adapter:
                if adapter_payload.get("shared_task_adapter_sha256") is not None:
                    raise RuntimeError(
                        "v182b bare adapter must not carry a shared task-adapter identity"
                    )
            elif not adapter_payload.get("shared_task_adapter_sha256"):
                raise RuntimeError("v182 lacks its frozen shared task-adapter identity")
            embedded_source = adapter_payload.get(
                "frozen_v182_layer34_source"
            ) or {}
            if not (
                embedded_source.get("schema") == V182_SOURCE_SCHEMA
                and isinstance(embedded_source.get("state_dict"), Mapping)
                and embedded_source.get("source_adapter_sha256")
                == adapter_payload.get("v182_frozen_source_adapter_sha256")
            ):
                raise RuntimeError("v182 embedded Phase-A source is incomplete")
            if args.adapter_report is None or not args.adapter_report.is_file():
                raise RuntimeError("v182 deployment requires its immutable report")
            if (
                args.v182_aggregate_report is None
                or not args.v182_aggregate_report.is_file()
            ):
                raise RuntimeError("v182 deployment requires its passed aggregate")
            v182_runtime_acceptance = (
                (
                    lambda report, **kwargs: validate_v182b_bare_training_report(
                        report,
                        pipeline_smoke_only=args.v182b_pipeline_smoke_only,
                        exploratory=args.allow_v182b_exploratory_provenance,
                        **kwargs,
                    )
                )
                if args.allow_v182b_bare_adapter
                else validate_v182_training_report
            )(
                json.loads(args.adapter_report.read_text(encoding="utf-8")),
                adapter_sha256=sha256_file(args.adapter),
                aggregate=json.loads(
                    args.v182_aggregate_report.read_text(encoding="utf-8")
                ),
            )
            if args.enable_v183_active_class_safe:
                if (
                    args.v183_mechanism_report is None
                    or not args.v183_mechanism_report.is_file()
                ):
                    raise RuntimeError(
                        "v183 deployment requires its immutable mechanism report"
                    )
                v183_runtime_acceptance = (
                    (
                        lambda report: validate_v182b_bare_mechanism_report(
                            report,
                            binding=v182_runtime_acceptance,
                            pipeline_smoke_only=args.v182b_pipeline_smoke_only,
                            exploratory=args.allow_v182b_exploratory_provenance,
                        )
                    )
                    if args.allow_v182b_bare_adapter
                    else validate_v183_mechanism_report
                )(
                    json.loads(
                        args.v183_mechanism_report.read_text(encoding="utf-8")
                    )
                )
        elif adapter_schema == V105_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v105"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v105_ranker = load_embedded_frozen_v102_ranker(frozen_ranker)
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "schema": V105_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_ranker_and_mtu3d_state_adaptive_confidence_"
                    "logit_residual"
                ),
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_frozen": True,
                "frozen_mtu3d_query_path_modified": False,
                "trainable_parameter_count": 18,
                "ptv3_zero_exact_frozen_mtu3d_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v105 confidence fusion architecture drift: {drift}")
            if observed.get("ranker_audit") != frozen_ranker.get("model_audit"):
                raise RuntimeError("v105 embedded ranker audit identity drift")
            if adapter_payload.get("formal_evidence_eligible") is not True:
                raise RuntimeError("v105 deployment is not formal-evidence eligible")
            if adapter_payload.get("selection_gate", {}).get("passed") is not True:
                raise RuntimeError("v105 deployment failed its frozen fusion gate")
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v105 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v105 Sonata checkpoint identity drift")
        elif adapter_schema == V108_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v108"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v108_ranker = load_embedded_frozen_v102_ranker(frozen_ranker)
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "schema": V108_ADAPTER_SCHEMA,
                "architecture": (
                    "frozen_ranker_and_mtu3d_state_adaptive_calibrated_"
                    "confidence_logit_residual"
                ),
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_frozen": True,
                "frozen_mtu3d_query_path_modified": False,
                "trainable_parameter_count": 18,
                "maximum_absolute_logit_residual_scale": V108_MAX_ABS_LOGIT_SCALE,
                "ptv3_zero_exact_frozen_mtu3d_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v108 confidence fusion architecture drift: {drift}")
            if observed.get("ranker_audit") != frozen_ranker.get("model_audit"):
                raise RuntimeError("v108 embedded ranker audit identity drift")
            if adapter_payload.get("formal_evidence_eligible") is not True:
                raise RuntimeError("v108 deployment is not formal-evidence eligible")
            deployment_fusion_gate_acceptance(adapter_payload)
            if adapter_payload.get("mtu3d_stage2_checkpoint_sha256") != sha256_file(
                args.stage2_checkpoint
            ):
                raise RuntimeError("v108 MTU3D stage-2 checkpoint identity drift")
            if adapter_payload.get("sonata_checkpoint_sha256") != sha256_file(
                args.sonata_checkpoint
            ):
                raise RuntimeError("v108 Sonata checkpoint identity drift")
        elif adapter_schema == V44_ADAPTER_SCHEMA:
            adapter_kind = "candidate_local_v44"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_ranker = adapter_payload.get("frozen_point_ranker") or {}
            embedded_v44_ranker = load_embedded_frozen_v43_ranker(frozen_ranker)
            ranker_source_sha = str(
                frozen_ranker.get("source_checkpoint_sha256", "")
            )
            required_architecture = {
                "architecture": (
                    "frozen_pretrained_v43_candidate_token_context_rank32_bridge_"
                    "after_layer3_before_layer4_v44"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "insertion_count_per_forward": 1,
                "bridge_rank": 32,
                "ranker_checkpoint_sha256": ranker_source_sha,
                "ranker_frozen": True,
                "candidate_local_token_context_used": True,
                "global_scene_pool_used": False,
                "point_tokens_appended_to_mtu3d_mv": False,
                "original_frozen_mtu3d_layer4_and_heads_consume_update": True,
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "zero_gate_exact_frozen_baseline": True,
                "goal_coordinates_used": False,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v44 point-ranker bridge architecture drift: {drift}")
            if observed.get("ranker_audit") != frozen_ranker.get("model_audit"):
                raise RuntimeError("v44 embedded ranker audit identity drift")
        elif adapter_schema == "nav3r-candidate-local-ptv3-mtu3d-adapter/v34":
            adapter_kind = "candidate_local_v34"
            observed = dict(adapter_payload.get("architecture") or {})
            frozen_probe = adapter_payload.get("frozen_information_probe") or {}
            required_architecture = {
                "architecture": (
                    "frozen_category_probe_gated_ptv3_rank8_lora_"
                    "after_layers3_and4_before_original_heads_v34"
                ),
                "human_insertion_after_layers": [3, 4],
                "zero_based_injection_layers": [2, 3],
                "late_insertion_before_original_heads": True,
                "lora_rank": 8,
                "attention_value_source": "frozen_ptv3_backbone_only",
                "late_lora_value_source": "frozen_ptv3_backbone_mean_max_only",
                "frozen_category_probe_used_as_gate_only": True,
                "frozen_category_probe_directly_added_to_action_logits": False,
                "frozen_category_probe_influences_point_residual": True,
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "global_point_pool_used": False,
                "per_candidate_ptv3_mean_max_used": True,
                "base_mtu3d_and_original_heads_frozen": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v34 point-LoRA adapter architecture drift: {drift}")
            if frozen_probe.get("schema") != (
                "nav3r-frozen-ptv3-candidate-linear-information-probe/v32"
            ):
                raise RuntimeError("v34 adapter lacks its frozen information probe")
            if frozen_probe.get("checkpoint_sha256") != observed.get(
                "frozen_category_probe_checkpoint_sha256"
            ):
                raise RuntimeError("v34 frozen information-probe identity drift")
            if not torch.is_tensor(frozen_probe.get("weight")):
                raise RuntimeError("v34 adapter lacks frozen probe weights")
        elif adapter_schema == "nav3r-candidate-local-ptv3-mtu3d-adapter/v33":
            adapter_kind = "candidate_local_v33"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "architecture": (
                    "candidate_ptv3_token_attention_meanmax_rank8_lora_"
                    "aux_rank_supervision_after_layer3_before_layer4_v33"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "lora_rank": 8,
                "auxiliary_rank": 64,
                "auxiliary_ranker_used_for_training_only": True,
                "auxiliary_ranker_used_for_deployed_action": False,
                "attention_value_source": "frozen_ptv3_backbone_only",
                "pooled_lora_value_source": (
                    "frozen_ptv3_backbone_mean_max_only"
                ),
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "global_point_pool_used": False,
                "per_candidate_ptv3_mean_max_used": True,
                "frozen_layer4_and_original_heads_consume_update": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v33 point-LoRA adapter architecture drift: {drift}")
        elif adapter_schema == "nav3r-candidate-local-ptv3-mtu3d-adapter/v32":
            adapter_kind = "candidate_local_v32"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "architecture": (
                    "candidate_conditioned_highres_ptv3_value_only_"
                    "after_layer3_before_layer4_v32"
                ),
                "human_insertion_after_layer": 3,
                "human_insertion_before_layer": 4,
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "insertion_count_per_forward": 1,
                "semantic_feature_dim": 768,
                "attention_value_source": "frozen_ptv3_backbone_only",
                "auxiliary_conditioning_can_generate_value_without_ptv3": False,
                "ptv3_backbone_zero_exact_frozen_baseline": True,
                "no_points_exact_frozen_baseline": True,
                "query_goal_only_residual_path": False,
                "global_point_pool_used": False,
                "point_tokens_appended_to_mv": False,
                "frozen_layer4_and_original_heads_consume_update": True,
            }
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v32 intermediate adapter architecture drift: {drift}")
        elif adapter_schema in {
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v27",
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v28",
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v29",
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v30",
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v31",
        }:
            adapter_version = adapter_schema.rsplit("/", 1)[-1]
            adapter_kind = f"candidate_local_direct_{adapter_version}"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "architecture": (
                    "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                    "semantic_direct_causal_logit_residual_v29"
                    if adapter_version == "v29"
                    else "candidate_local_highres_ptv3_same_source_semantic_"
                    "direct_causal_logit_residual_v28"
                    if adapter_version == "v28"
                    else "candidate_local_highres_ptv3_direct_causal_logit_residual_v27"
                ),
                "fusion_site": "after_frozen_mtu3d_ground_and_decision_heads",
                "global_point_pool_used": False,
                "point_tokens_appended_to_mv": False,
                "query_goal_only_residual_path": False,
                "zero_gate_exact_frozen_baseline": True,
                "empty_evidence_exact_frozen_baseline": True,
            }
            if adapter_version in {"v27", "v28", "v29"}:
                required_architecture["null_memory_response_subtracted"] = True
            if adapter_version in {"v28", "v29", "v30", "v31"}:
                required_architecture.update(
                    {
                        "semantic_feature_dim": 768,
                        "same_source_rgb_segment_semantics": True,
                        "semantic_lifting_uses_goal_coordinates": False,
                        "semantic_lifting_uses_teacher_labels": False,
                    }
                )
            if adapter_version in {"v29", "v30", "v31"}:
                required_architecture[
                    "semantic_features_preencoded_by_frozen_mtu3d_mv_encoder"
                ] = True
            if adapter_version == "v30":
                required_architecture.update(
                    {
                        "architecture": (
                            "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                            "shared_low_rank_semantic_geometry_compatibility_v30"
                        ),
                        "compatibility_rank": 32,
                        "shared_query_semantic_lora": True,
                        "ptv3_low_rank_bilinear_compatibility": True,
                        "fixed_candidate_masked_mean_max_pool": True,
                    }
                )
            if adapter_version == "v31":
                required_architecture.update(
                    {
                        "architecture": (
                            "candidate_local_highres_ptv3_frozen_mtu3d_mv_aligned_"
                            "low_rank_causal_cross_attention_v31"
                        ),
                        "fusion_site": (
                            "after_shared_mtu3d_task_ground_and_decision_heads"
                        ),
                        "attention_rank": 64,
                        "candidate_local_token_attention": True,
                        "relative_xyz_directly_affects_attention": True,
                    }
                )
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(
                    f"{adapter_version} direct residual architecture drift: {drift}"
                )
        elif adapter_schema in {
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v25",
            "nav3r-candidate-local-ptv3-mtu3d-adapter/v26",
        }:
            adapter_kind = "candidate_local_v25"
            observed = dict(adapter_payload.get("architecture") or {})
            required_architecture = {
                "insertion_after_zero_based_layer": 2,
                "insertion_before_zero_based_layer": 3,
                "global_point_pool_used": False,
                "point_tokens_appended_to_mv": False,
            }
            if adapter_schema.endswith("/v26"):
                required_architecture.update(
                    {
                        "architecture": (
                            "candidate_local_highres_ptv3_evidence_centered_"
                            "single_mtu3d_insertion_v26"
                        ),
                        "null_memory_response_subtracted": True,
                        "query_goal_only_residual_path": False,
                    }
                )
            else:
                required_architecture["architecture"] = (
                    "candidate_local_highres_ptv3_single_mtu3d_insertion_v25"
                )
            drift = {
                key: (observed.get(key), expected_value)
                for key, expected_value in required_architecture.items()
                if observed.get(key) != expected_value
            }
            if drift:
                raise RuntimeError(f"v25 candidate adapter architecture drift: {drift}")
        else:
            adapter_kind = "legacy_global_semantic"
            observed = {
                key: adapter_payload.get(key) for key in legacy_expected
            }
            if observed != legacy_expected:
                raise RuntimeError(
                    "adapter architecture mismatch: "
                    f"{observed} != {legacy_expected}"
                )
            calibration = adapter_payload.get("logit_calibration") or {}

        if args.allow_v166_exploratory_oof and adapter_kind != "candidate_local_v166":
            raise RuntimeError(
                "--allow-v166-exploratory-oof is valid only for a v166 adapter"
            )
        if args.allow_v175_bounded_source_pilot and adapter_kind != "candidate_local_v172":
            raise RuntimeError(
                "--allow-v175-bounded-source-pilot is valid only for v172 source"
            )
        if (
            args.allow_v177_bounded_source_training_capture
            and adapter_kind != "candidate_local_v172"
        ):
            raise RuntimeError(
                "--allow-v177-bounded-source-training-capture is valid only for v172 source"
            )
        if (
            args.v170_fast_aggregate_report is not None
            and adapter_kind != "candidate_local_v170"
        ):
            raise RuntimeError(
                "--v170-fast-aggregate-report is valid only for a v170 adapter"
            )
        if (
            args.v171_fast_aggregate_report is not None
            and adapter_kind != "candidate_local_v171"
        ):
            raise RuntimeError(
                "--v171-fast-aggregate-report is valid only for a v171 adapter"
            )
        if (
            args.v172_aggregate_report is not None
            and adapter_kind != "candidate_local_v172"
        ):
            raise RuntimeError(
                "--v172-aggregate-report is valid only for a v172 adapter"
            )
        if (
            args.v178_aggregate_report is not None
            and adapter_kind != "candidate_local_v178"
        ):
            raise RuntimeError(
                "--v178-aggregate-report is valid only for a v178 adapter"
            )
        if (
            args.v182_aggregate_report is not None
            and adapter_kind != "candidate_local_v182"
        ):
            raise RuntimeError(
                "--v182-aggregate-report is valid only for a v182 adapter"
            )
        if args.enable_v183_active_class_safe and adapter_kind != "candidate_local_v182":
            raise RuntimeError(
                "--enable-v183-active-class-safe is valid only for a v182 adapter"
            )
        if args.v183_mechanism_report is not None and not args.enable_v183_active_class_safe:
            raise RuntimeError(
                "--v183-mechanism-report requires --enable-v183-active-class-safe"
            )
        if args.allow_v182b_bare_adapter and not (
            adapter_kind == "candidate_local_v182"
            and args.adapter_report is not None
            and args.v182_aggregate_report is not None
        ):
            raise RuntimeError(
                "--allow-v182b-bare-adapter requires a candidate_local_v182 adapter "
                "with its v182b bare report and three-seed aggregate"
            )
        if args.allow_v171_on_policy_training_capture and not (
            adapter_kind == "candidate_local_v171"
            and args.adapter_report is not None
            and args.v171_fast_aggregate_report is not None
        ):
            raise RuntimeError(
                "v171 on-policy capture requires an accepted candidate_local_v171 adapter"
            )
        if args.allow_v177_bounded_source_training_capture and not (
            adapter_kind == "candidate_local_v172"
            and args.adapter_report is not None
            and args.v172_aggregate_report is None
        ):
            raise RuntimeError(
                "v177 bounded capture requires an accepted candidate_local_v172 source"
            )

    model = PQ3DModel(
        str(args.stage1_checkpoint.resolve().parent),
        str(args.stage2_checkpoint.resolve().parent),
        min_decision_num=3,
        fastsam_checkpoint=str(args.fastsam_checkpoint.resolve()),
    )
    checkpoint_report = load_original_mtu3d_checkpoint(
        model.pq3d_stage2,
        args.stage2_checkpoint,
        allowed_missing_keys=(
            MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS
            if args.stage2_checkpoint_profile in {"ovon", "sg3d"}
            else ()
        ),
    )
    checkpoint_report["declared_profile"] = args.stage2_checkpoint_profile
    for parameter in model.pq3d_stage1.parameters():
        parameter.requires_grad = False
    for parameter in model.pq3d_stage2.parameters():
        parameter.requires_grad = False
    model.pq3d_stage1.eval()
    model.pq3d_stage2.eval()
    task_adapter = None
    task_adapter_payload = None
    if args.task_adapter is not None:
        task_adapter, task_adapter_payload = load_frozen_mtu3d_task_adapter(
            str(args.task_adapter.resolve()),
            device=device,
            expected_stage2_sha256=sha256_file(args.stage2_checkpoint),
        )
        if args.policy == "nav3r_zplusm_mtu3d":
            expected_task_sha = adapter_payload.get("shared_task_adapter_sha256")
            observed_task_sha = sha256_file(args.task_adapter.resolve())
            if expected_task_sha != observed_task_sha:
                raise RuntimeError(
                    "point adapter and online shared task-adapter identities disagree"
                )

    system = None
    point_encoder = None
    cumulative = None
    point_cache: dict[str, Any] | None = None
    point_reference_pose_c2w: np.ndarray | None = None
    point_cache_dirty = False
    last_accepted_point_runtime: dict[str, Any] | None = None
    last_point_attempt_runtime: dict[str, Any] | None = None
    reconstruction_attempted_updates = 0
    reconstruction_accepted_updates = 0
    reconstruction_rejected_updates = 0
    last_accepted_reconstruction_rgb: np.ndarray | None = None
    last_accepted_reconstruction_depth: np.ndarray | None = None
    last_accepted_reconstruction_pose: np.ndarray | None = None
    pending_last_accepted_anchor_rebootstrap = False
    reconstruction_error: str | None = None
    seen_geometry_pose_keys: set[bytes] = set()
    point_runtime_required = bool(
        args.policy == "nav3r_zplusm_mtu3d" or args.capture_training_cache
    )
    if point_runtime_required:
        candidate_local = bool(
            args.capture_training_cache
            or adapter_kind
            in {
                "candidate_local_v25",
                "candidate_local_direct_v27",
                "candidate_local_direct_v28",
                "candidate_local_direct_v29",
                "candidate_local_direct_v30",
                "candidate_local_direct_v31",
                "candidate_local_v32",
                "candidate_local_v33",
                "candidate_local_v34",
                "candidate_local_v44",
                "candidate_local_v60",
                "candidate_local_v105",
                "candidate_local_v108",
                "candidate_local_v152",
                "candidate_local_v166",
                "candidate_local_v170",
                "candidate_local_v173",
                "candidate_local_v171",
                "candidate_local_v172",
                "candidate_local_v178",
                "candidate_local_v182",
            }
        )
        point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
            checkpoint=str(args.sonata_checkpoint.resolve()),
            download_root=str(args.sonata_checkpoint.resolve().parent),
            hidden_size=768,
            num_tokens=64 if candidate_local else 256,
            freeze_backbone=True,
            enable_flash=False,
            patch_size=128,
            shuffle_orders=False,
            deterministic_inference_seed=20260805,
            initial_fusion_scale=0.01,
            retain_high_resolution_cache=candidate_local,
        ).to(device)
        if adapter_kind == "candidate_local_v152":
            if embedded_v152_ranker is None:
                raise RuntimeError("v152 adapter did not load its frozen point ranker")
            system = MTU3DPTV3AdvantageQueryFusionV152System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v152_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
                bridge_rank=32,
            ).to(device)
            configure_frozen_v152_training(system)
        elif adapter_kind == "candidate_local_v166":
            if embedded_v166_ranker is None:
                raise RuntimeError("v166 adapter did not load its embedded v140 ranker")
            system = MTU3DPTV3JointActionFusionV166System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v166_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
                hidden_rank=64,
                geometry_rank=8,
            ).to(device)
            configure_frozen_v166_training(system)
        elif adapter_kind in {"candidate_local_v170", "candidate_local_v173"}:
            system = MTU3DPTV3EarlyTokenSRTV170System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                lora_rank=8,
                lora_alpha=8.0,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif adapter_kind == "candidate_local_v171":
            system = MTU3DPTV3EarlyTokenGroundV171System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                lora_rank=8,
                lora_alpha=8.0,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif adapter_kind == "candidate_local_v172":
            system = MTU3DPTV3OnPolicyTrustV172System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                lora_rank=8,
                lora_alpha=8.0,
                trust_hidden_dim=32,
            ).to(device)
            embedded_source = adapter_payload[
                "frozen_v171_early_token_source"
            ]
            load_frozen_v171_early_token_source(
                system, embedded_source["state_dict"]
            )
            configure_frozen_v172_training(system)
        elif adapter_kind == "candidate_local_v178":
            system = MTU3DPTV3EarlyQualityGroundV178System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                lora_rank=8,
                lora_alpha=8.0,
                quality_hidden_dim=32,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif adapter_kind == "candidate_local_v182":
            system = build_v182_runtime_system(
                MTU3DPTV3Layer34QualityV182System,
                point_encoder,
                model.pq3d_stage2,
                device=device,
            )
            embedded_source = adapter_payload["frozen_v182_layer34_source"]
            load_frozen_v182_source(system, embedded_source["state_dict"])
            configure_v182_gate_training(system)
        elif adapter_kind == "candidate_local_v108":
            if embedded_v108_ranker is None:
                raise RuntimeError("v108 adapter did not load its frozen point ranker")
            system = MTU3DPTV3CalibratedConfidenceLogitFusionV108System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v108_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
            ).to(device)
            configure_frozen_v108_training(
                system,
                ground_only=bool(adapter_payload.get("ground_only_fusion")),
            )
        elif adapter_kind == "candidate_local_v105":
            if embedded_v105_ranker is None:
                raise RuntimeError("v105 adapter did not load its frozen point ranker")
            system = MTU3DPTV3ConfidenceLogitFusionV105System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v105_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
            ).to(device)
            configure_frozen_v105_training(
                system,
                ground_only=bool(adapter_payload.get("ground_only_fusion")),
            )
        elif adapter_kind == "candidate_local_v60":
            if embedded_v60_ranker is None:
                raise RuntimeError("v60 adapter did not load its frozen point ranker")
            system = MTU3DPTV3InstructionRankerFusionV60System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v60_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
                bridge_rank=32,
            ).to(device)
            configure_frozen_v60_training(system)
        elif adapter_kind == "candidate_local_v44":
            if embedded_v44_ranker is None:
                raise RuntimeError("v44 adapter did not load its frozen point ranker")
            system = MTU3DPTV3PretrainedRankerFusionV44System(
                point_encoder,
                model.pq3d_stage2,
                ranker=embedded_v44_ranker,
                ranker_checkpoint_sha256=(observed or {})[
                    "ranker_checkpoint_sha256"
                ],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
                bridge_rank=32,
            ).to(device)
            configure_frozen_v44_training(system)
        elif adapter_kind == "candidate_local_v34":
            frozen_probe = adapter_payload["frozen_information_probe"]
            system = MTU3DPTV3CandidateMemoryV34System(
                point_encoder,
                model.pq3d_stage2,
                category_probe_weight=frozen_probe["weight"],
                categories=frozen_probe["categories"],
                probe_checkpoint_sha256=frozen_probe["checkpoint_sha256"],
                point_feature_dim=1088,
                semantic_feature_dim=768,
                lora_rank=8,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
            constructed_probe_audit = system.point_memory_adapter.audit()
            for key in (
                "frozen_category_probe_categories",
                "frozen_category_probe_checkpoint_sha256",
                "frozen_category_probe_tensor_sha256",
            ):
                if constructed_probe_audit.get(key) != observed.get(key):
                    raise RuntimeError(
                        f"v34 embedded frozen information-probe drift for {key}"
                    )
        elif adapter_kind == "candidate_local_v33":
            system = MTU3DPTV3CandidateMemoryV33System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
                lora_rank=8,
                auxiliary_rank=64,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif adapter_kind == "candidate_local_v32":
            system = MTU3DPTV3CandidateMemoryV32System(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=768,
                layer_index=2,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif adapter_kind in {
            "candidate_local_direct_v27",
            "candidate_local_direct_v28",
            "candidate_local_direct_v29",
            "candidate_local_direct_v30",
            "candidate_local_direct_v31",
        }:
            system = MTU3DPTV3CandidateLogitResidualSystem(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                hidden_size=768,
                num_heads=12,
                semantic_feature_dim=(observed or {}).get("semantic_feature_dim"),
                semantic_features_preencoded_by_mtu3d=(
                    adapter_kind in {
                        "candidate_local_direct_v29",
                        "candidate_local_direct_v30",
                        "candidate_local_direct_v31",
                    }
                ),
                compatibility_rank=(
                    32 if adapter_kind == "candidate_local_direct_v30" else None
                ),
                causal_cross_attention_rank=(
                    64 if adapter_kind == "candidate_local_direct_v31" else None
                ),
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        elif candidate_local:
            system = MTU3DPTV3CandidateMemorySystem(
                point_encoder,
                model.pq3d_stage2,
                point_feature_dim=1088,
                semantic_feature_dim=(observed or {}).get("semantic_feature_dim"),
                layer_index=2,
            ).to(device)
            configure_frozen_candidate_memory_training(system)
        else:
            system = MTU3DPTV3System(
                point_encoder,
                model.pq3d_stage2,
                enable_spatial_residual=False,
                enable_global_semantic_residual=True,
                append_point_tokens=False,
                point_decision_residual_enabled=False,
                global_semantic_bottleneck_size=64,
                initial_residual_fusion_scale=0.01,
            ).to(device)
            configure_frozen_adapter_training(system)
        if args.policy == "nav3r_zplusm_mtu3d":
            state = adapter_payload.get("state_dict", adapter_payload)
            _load_adapter_state(system, state)
            if adapter_kind == "candidate_local_v166":
                system.point_memory_adapter.configure_deployment_multipliers(
                    candidate=float(args.v166_deployment_candidate_multiplier),
                    candidate_type=float(args.v166_deployment_type_multiplier),
                )
            if adapter_kind == "candidate_local_v152":
                constructed = system.point_memory_adapter.audit()
                if constructed != observed:
                    raise RuntimeError(
                        "v152 loaded adapter architecture/parameter audit drift"
                    )
            if adapter_kind in {
                "candidate_local_v170", "candidate_local_v173",
                "candidate_local_v171",
                "candidate_local_v172",
                "candidate_local_v178",
                "candidate_local_v182",
            }:
                constructed = system.point_memory_adapter.audit()
                invariant_observed = {
                    key: value
                    for key, value in (observed or {}).items()
                    if key not in {
                        "last_forward", "last_trust_forward", "quality_gates",
                        "gate_audit"
                    }
                }
                invariant_constructed = {
                    key: value
                    for key, value in constructed.items()
                    if key not in {
                        "last_forward", "last_trust_forward", "quality_gates",
                        "gate_audit"
                    }
                }
                if invariant_constructed != invariant_observed:
                    raise RuntimeError(
                        f"{adapter_kind} loaded architecture/parameter audit drift"
                    )
            if adapter_kind == "legacy_global_semantic":
                system.configure_logit_calibration(
                    enabled=bool(calibration.get("enabled", False)),
                    ground_temperature=float(calibration.get("ground_temperature", 1.0)),
                    ground_bias=float(calibration.get("ground_bias", 0.0)),
                    decision_temperature=float(calibration.get("decision_temperature", 1.0)),
                )
        system.eval()
        if args.candidate_local_control_mode == "raw_rgbd_ptv3":
            cumulative = CumulativeRawRGBD(
                maximum_points=args.maximum_cumulative_points,
                voxel_m=args.cumulative_voxel_m,
                sensor_hfov_degrees=float(args.sensor_hfov_degrees),
                pixel_stride=2,
            )
        else:
            from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider

            provider = ZPlusMGeometryProvider(
                weights_path=args.zplusm_weights,
                mvsplat_checkpoint=args.mvsplat_checkpoint,
                mvsplat_encoder_config=args.mvsplat_config,
                device="cuda:0",
                image_width=518,
                image_height=392,
                max_pairs=6,
                min_opacity=0.2,
                max_points=120_000,
                outlier_quantile=0.99,
                sensor_hfov_deg=float(args.sensor_hfov_degrees),
            )
            cumulative = CumulativeZPlusM(
                provider=provider,
                maximum_points=args.maximum_cumulative_points,
                voxel_m=args.cumulative_voxel_m,
                minimum_scale_matches=args.minimum_scale_matches,
                maximum_median_depth_error_m=args.maximum_median_depth_error_m,
                maximum_p90_depth_error_m=args.maximum_p90_depth_error_m,
            )

    def apply_calibration(output: dict[str, Any]) -> dict[str, Any]:
        if not bool(calibration.get("enabled", False)):
            return output
        ground_temperature = float(calibration.get("ground_temperature", 1.0))
        ground_bias = float(calibration.get("ground_bias", 0.0))
        decision_temperature = float(calibration.get("decision_temperature", 1.0))
        for key in ("ground_logits", "og3d_logits"):
            if key in output:
                output[key] = (output[key] + ground_bias) / ground_temperature
        if "decision_logits" in output:
            output["decision_logits"] = output["decision_logits"] / decision_temperature
        return output

    pending_capture_path: Path | None = None
    pending_capture_metadata: dict[str, Any] | None = None
    last_capture_result: dict[str, Any] | None = None
    last_wrong_scene_control: dict[str, Any] | None = None
    last_shared_counterfactual_audit: dict[str, Any] | None = None
    last_pre_ptv3_coordinate_control: dict[str, Any] | None = None
    last_v183_active_class_audit: dict[str, Any] | None = None
    current_episode_identity = ""
    current_scene_id = ""
    current_goal_category = ""
    current_decision_index = -1

    def stage2_runner(batch: dict[str, Any], latest_state: Any) -> dict[str, Any]:
        nonlocal point_cache, point_reference_pose_c2w, last_capture_result
        nonlocal last_wrong_scene_control, last_shared_counterfactual_audit
        nonlocal last_v183_active_class_audit
        nonlocal last_p1_audit, last_gate
        last_p1_audit = None
        last_gate = None
        last_wrong_scene_control = None
        last_shared_counterfactual_audit = None
        last_v183_active_class_audit = None
        # Preserve the official online MTU3D coordinate contract: candidates
        # and accumulated objects remain in HM3D world coordinates.  The
        # selected target is therefore already a Habitat-world waypoint.
        official_world_batch = clone_tensor_container(dict(batch))
        baseline = model.pq3d_stage2(
            clone_tensor_container(official_world_batch)
        )
        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
        if task_adapter is not None:
            baseline = task_adapter.apply(
                baseline, official_world_batch, gate_mode="public"
            )

        def candidate_local_batch() -> dict[str, Any]:
            if point_reference_pose_c2w is None:
                raise RuntimeError(
                    "candidate-local point cache has no synchronized reference pose"
                )
            aligned = clone_tensor_container(official_world_batch)
            spatial_locations = {
                "query_locs": aligned["query_locs"].clone(),
                "seg_center": aligned["seg_center"].clone(),
            }
            transform_mtu3d_hm3d_locations_to_agent_frame(
                spatial_locations,
                torch.as_tensor(
                    point_reference_pose_c2w,
                    dtype=aligned["query_locs"].dtype,
                    device=aligned["query_locs"].device,
                ),
                keys=("query_locs", "seg_center"),
            )
            aligned["ptv3_query_locs"] = spatial_locations["query_locs"]
            aligned["ptv3_segment_locs"] = spatial_locations["seg_center"]
            aligned["ptv3_segment_semantic_features"] = aligned["mv_seg_fts"]
            aligned["ptv3_segment_valid"] = aligned["mv_seg_pad_masks"].bool()
            if adapter_kind in {
                "candidate_local_v34",
                "candidate_local_v44",
                "candidate_local_v105",
                "candidate_local_v108",
                "candidate_local_v152",
                "candidate_local_v166",
            }:
                categories = (
                    system.point_memory_adapter.ranker.categories
                    if adapter_kind in {
                        "candidate_local_v44",
                        "candidate_local_v105",
                        "candidate_local_v108",
                        "candidate_local_v152",
                        "candidate_local_v166",
                    }
                    else system.point_memory_adapter.fusion.categories
                )
                try:
                    category_index = categories.index(current_goal_category)
                except ValueError as error:
                    raise RuntimeError(
                        "official ObjectNav goal category is outside the frozen "
                        f"{adapter_kind} point-information vocabulary"
                    ) from error
                aligned["nav3r_goal_category_index"] = torch.tensor(
                    [category_index], dtype=torch.long, device=device
                )
            attach_runtime_online_decision_index(
                aligned,
                adapter_kind=adapter_kind,
                current_decision_index=current_decision_index,
                device=device,
            )
            return aligned

        last_capture_result = None
        if args.capture_training_cache and pending_capture_path is not None:
            if system is None or point_cache is None:
                last_capture_result = {
                    "saved": False,
                    "reason": "no_quality_gated_point_cache",
                }
            else:
                capture_batch = candidate_local_batch()
                # The baseline forward has already produced the exact frozen
                # MTU3D prompt activations.  Copy those activations into the
                # causal artifact so VLN training and runtime consume the same
                # instruction representation.  This is not a second language
                # model and contains no target coordinates.
                for key in ("mtu3d_goal_tokens", "mtu3d_goal_valid"):
                    value = baseline.get(key)
                    if not torch.is_tensor(value):
                        raise RuntimeError(
                            "frozen MTU3D baseline did not expose " + key
                        )
                    capture_batch[key] = value.detach().clone()
                goal_tokens = capture_batch["mtu3d_goal_tokens"]
                goal_valid = capture_batch["mtu3d_goal_valid"].bool()
                if (
                    goal_tokens.ndim != 3
                    or goal_valid.shape != goal_tokens.shape[:2]
                    or not bool(goal_valid.any(dim=1).all())
                ):
                    raise RuntimeError(
                        "frozen MTU3D prompt activation shape/mask is invalid"
                    )
                local_memory = system.prepare_local_memory(
                    capture_batch, point_cache, gate_mode="public"
                )
                capture_path = pending_capture_path.resolve()
                capture_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = capture_path.with_suffix(capture_path.suffix + ".tmp")
                payload = {
                    "schema": "nav3r-online-candidate-local-decision-cache/v26",
                    "episode_identity_sha256": str(
                        (pending_capture_metadata or {})["episode_identity_sha256"]
                    ),
                    "decision_index": int(
                        (pending_capture_metadata or {})["decision_index"]
                    ),
                    "split": str((pending_capture_metadata or {})["split"]),
                    "rollout_policy": (
                        "frozen_v175_bounded_source_policy"
                        if args.allow_v177_bounded_source_training_capture
                        else "frozen_v171_point_policy"
                        if args.allow_v171_on_policy_training_capture
                        else "frozen_mtu3d_baseline"
                    ),
                    "collector_point_adapter_sha256": (
                        sha256_file(args.adapter)
                        if point_policy_capture
                        else None
                    ),
                    "collector_shared_task_adapter_sha256": (
                        sha256_file(args.task_adapter)
                        if point_policy_capture
                        and args.task_adapter is not None
                        else None
                    ),
                    "baseline_logits_source": (
                        "frozen_mtu3d_plus_shared_point_free_task_adapter"
                        if point_policy_capture
                        else "raw_frozen_mtu3d_or_declared_collection_policy"
                    ),
                    "captured_before_policy_decision": True,
                    "goal_coordinates_in_artifact": False,
                    "frozen_mtu3d_prompt_activation_in_artifact": True,
                    "frozen_mtu3d_prompt_activation_source": (
                        "same_stage2_forward_used_for_frozen_baseline"
                    ),
                    "second_language_model_used_for_point_goal": False,
                    "batch": capture_tensor_container(capture_batch),
                    "local_memory": capture_tensor_container(local_memory),
                    "point_reference_pose_c2w_opengl": np.asarray(
                        point_reference_pose_c2w, dtype=np.float32
                    ),
                    "baseline_ground_logits": baseline[
                        "ground_logits"
                    ].detach().cpu(),
                    "baseline_decision_logits": baseline[
                        "decision_logits"
                    ].detach().cpu(),
                    "frozen_checkpoint_sha256": {
                        "mtu3d_stage2": sha256_file(args.stage2_checkpoint),
                        "sonata_ptv3": sha256_file(args.sonata_checkpoint),
                    },
                    "local_feature_storage_dtype": "float16",
                    "reconstruction_quality": reconstruction_quality_snapshot(
                        last_attempt=last_point_attempt_runtime,
                        last_accepted=last_accepted_point_runtime,
                        attempted_updates=reconstruction_attempted_updates,
                        accepted_updates=reconstruction_accepted_updates,
                        rejected_updates=reconstruction_rejected_updates,
                    ),
                }
                torch.save(payload, temporary)
                os.replace(temporary, capture_path)
                last_capture_result = {
                    "saved": True,
                    "path": str(capture_path),
                    "candidate_count": int(
                        capture_batch["query_pad_masks"].bool().sum().item()
                    ),
                    "candidate_with_point_evidence_count": int(
                        (
                            local_memory["local_has_evidence"].bool()
                            & capture_batch["query_pad_masks"].bool()
                        ).sum().item()
                    ),
                    "local_token_count": int(
                        local_memory["local_point_mask"].bool().sum().item()
                    ),
                }

        fusion_active = bool(
            args.policy == "nav3r_zplusm_mtu3d"
            and system is not None
            and point_cache is not None
        )
        if not fusion_active:
            output = apply_calibration(baseline)
            output["nav3r_point_branch_active"] = False
            assert torch.equal(output["ground_logits"], bare_native_ground)
            zero = output["ground_logits"].new_zeros(())
            output["nav3r_ground_max_abs_delta"] = zero
            output["nav3r_decision_max_abs_delta"] = zero
            output["nav3r_ground_argmax_equal"] = True
            output["nav3r_decision_argmax_equal"] = True
            output["nav3r_no_point_baseline_abstention"] = bool(
                args.policy == "nav3r_zplusm_mtu3d"
                and args.allow_cpl_no_point_baseline_abstention
            )
            output["nav3r_no_point_exact_baseline_code_path"] = bool(
                args.policy == "nav3r_zplusm_mtu3d"
                and args.allow_cpl_no_point_baseline_abstention
            )
        else:
            fused_batch = clone_tensor_container(official_world_batch)
            if adapter_kind in {
                "candidate_local_v25",
                "candidate_local_direct_v27",
                "candidate_local_direct_v28",
                "candidate_local_direct_v29",
                "candidate_local_direct_v30",
                "candidate_local_direct_v31",
                "candidate_local_v32",
                "candidate_local_v33",
                "candidate_local_v34",
                "candidate_local_v44",
                "candidate_local_v60",
                "candidate_local_v105",
                "candidate_local_v108",
                "candidate_local_v152",
                "candidate_local_v166",
                "candidate_local_v170",
                "candidate_local_v173",
                "candidate_local_v171",
                "candidate_local_v172",
                "candidate_local_v178",
                "candidate_local_v182",
            }:
                fused_batch = candidate_local_batch()
                if adapter_kind in {
                    "candidate_local_v178", "candidate_local_v182"
                }:
                    # The quality gate may consume only diagnostics available at
                    # this exact online decision.  In particular, it must not
                    # read teacher labels or any future reconstruction update.
                    fused_batch["nav3r_reconstruction_quality"] = (
                        reconstruction_quality_snapshot(
                            last_attempt=last_point_attempt_runtime,
                            last_accepted=last_accepted_point_runtime,
                            attempted_updates=reconstruction_attempted_updates,
                            accepted_updates=reconstruction_accepted_updates,
                            rejected_updates=reconstruction_rejected_updates,
                        )
                    )
                if (
                    args.candidate_local_control_mode
                    in {
                        "none",
                        "raw_rgbd_ptv3",
                        *PRE_PTV3_COORDINATE_CONTROL_MODES,
                    }
                    and not args.shared_counterfactual_audit_v152
                ):
                    output = system.forward_public_from_point_cache(
                        fused_batch,
                        point_cache,
                        baseline_output=baseline,
                        **(
                            {"gate_mode": "raw"}
                            if adapter_kind == "candidate_local_v172"
                            and (
                                args.allow_v175_bounded_source_pilot
                                or args.allow_v177_bounded_source_training_capture
                            )
                            else {}
                        ),
                    )
                else:
                    local_memory = system.prepare_local_memory(
                        fused_batch, point_cache, gate_mode="public"
                    )
                    if args.shared_counterfactual_audit_v152:
                        output = system.forward_public_from_local_memory(
                            fused_batch,
                            local_memory,
                            baseline_output=baseline,
                        )
                        zero_output = system.forward_public_from_local_memory(
                            fused_batch,
                            apply_candidate_local_control(
                                local_memory, "zero_point_evidence"
                            ),
                            baseline_output=baseline,
                        )
                        ptv3_zero_output = system.forward_public_from_local_memory(
                            fused_batch,
                            apply_candidate_local_control(
                                local_memory, "ptv3_backbone_zero"
                            ),
                            baseline_output=baseline,
                        )
                        if task_adapter is not None:
                            for counterfactual in (
                                output,
                                zero_output,
                                ptv3_zero_output,
                            ):
                                counterfactual["ground_logits"] = (
                                    counterfactual["ground_logits"]
                                    + baseline["mtu3d_task_ground_delta"]
                                )
                                counterfactual["og3d_logits"] = counterfactual[
                                    "ground_logits"
                                ]
                                counterfactual["decision_logits"] = (
                                    counterfactual["decision_logits"]
                                    + baseline["mtu3d_task_decision_delta"]
                                )
                        expected_baseline = {
                            "ground_logits": system.logit_calibrator.ground(
                                baseline["ground_logits"]
                            ),
                            "decision_logits": system.logit_calibrator.decision(
                                baseline["decision_logits"]
                            ),
                        }
                        last_shared_counterfactual_audit = (
                            build_shared_counterfactual_audit(
                                batch=fused_batch,
                                baseline=expected_baseline,
                                correct=output,
                                zero_point_evidence=zero_output,
                                ptv3_backbone_zero=ptv3_zero_output,
                            )
                        )
                    elif args.candidate_local_control_mode.startswith("wrong_scene_"):
                        replica = int(args.candidate_local_control_mode.rsplit("_", 1)[-1])
                        target_point_counts = local_memory[
                            "local_point_mask"
                        ].bool().sum(dim=-1)
                        target_semantic_counts = (
                            local_memory["local_point_mask"].bool()
                            & local_memory["local_semantic_mask"].bool()
                        ).sum(dim=-1)
                        source_row = select_wrong_scene_source(
                            wrong_scene_bank_rows,
                            target_scene_id=current_scene_id,
                            target_category=current_goal_category,
                            target_decision_index=current_decision_index,
                            target_candidate_count=int(
                                fused_batch["query_pad_masks"].bool().sum().item()
                            ),
                            target_covered_candidate_count=int(
                                local_memory["local_has_evidence"].bool().sum().item()
                            ),
                            target_local_token_count=int(
                                local_memory["local_point_mask"].bool().sum().item()
                            ),
                            replica=replica,
                        )
                        source_memory = load_validated_wrong_scene_memory(
                            source_row, device
                        )
                        control_seed = int.from_bytes(
                            hashlib.sha256(
                                (
                                    f"wrong-scene-v30|{replica}|"
                                    f"{current_episode_identity}|{current_decision_index}"
                                ).encode("utf-8")
                            ).digest()[:8],
                            "little",
                        )
                        local_memory = transplant_wrong_scene_memory_matched(
                            local_memory, source_memory, seed=control_seed
                        )
                        matched_point_counts = local_memory[
                            "local_point_mask"
                        ].bool().sum(dim=-1)
                        matched_semantic_counts = (
                            local_memory["local_point_mask"].bool()
                            & local_memory["local_semantic_mask"].bool()
                        ).sum(dim=-1)
                        if not torch.equal(target_point_counts, matched_point_counts):
                            raise RuntimeError(
                                "wrong-scene control changed per-candidate point counts"
                            )
                        if not torch.equal(
                            target_semantic_counts, matched_semantic_counts
                        ):
                            raise RuntimeError(
                                "wrong-scene control changed semantic coverage counts"
                            )
                        last_wrong_scene_control = {
                            "schema": "nav3r-online-wrong-scene-control/v30",
                            "replica": replica,
                            "source_split": str(source_row.get("split")),
                            "source_scene_id": str(source_row["scene_id"]),
                            "source_episode_identity_sha256": str(
                                source_row["episode_identity_sha256"]
                            ),
                            "source_decision_index": int(
                                source_row["decision_index"]
                            ),
                            "source_cache_path": str(
                                Path(source_row["training_cache_path"]).resolve()
                            ),
                            "target_scene_id": current_scene_id,
                            "source_object_category": source_row.get(
                                "object_category"
                            ),
                            "target_object_category": (
                                current_goal_category or None
                            ),
                            "same_object_category": (
                                str(source_row.get("object_category", ""))
                                == str(current_goal_category)
                                if current_goal_category
                                else None
                            ),
                            "same_scene": bool(
                                str(source_row["scene_id"]) == current_scene_id
                            ),
                            "selection_uses_navigation_outcomes": False,
                            "goal_coordinates_loaded": False,
                            "per_candidate_point_counts_exactly_matched": True,
                            "per_candidate_semantic_counts_exactly_matched": True,
                            "target_local_token_count": int(
                                matched_point_counts.sum().item()
                            ),
                            "target_semantic_token_count": int(
                                matched_semantic_counts.sum().item()
                            ),
                        }
                    else:
                        local_memory = apply_candidate_local_control(
                            local_memory, args.candidate_local_control_mode
                        )
                    output = system.forward_public_from_local_memory(
                        fused_batch,
                        local_memory,
                        baseline_output=baseline,
                        **(
                            {"gate_mode": "raw"}
                            if adapter_kind == "candidate_local_v172"
                            and (
                                args.allow_v175_bounded_source_pilot
                                or args.allow_v177_bounded_source_training_capture
                            )
                            else {}
                        ),
                    )
                query_valid = fused_batch["query_pad_masks"].bool()
                local_has = output["ptv3_local_has_evidence"].bool()
                output["ptv3_candidate_coverage_rate"] = (
                    (local_has & query_valid).sum().float()
                    / query_valid.sum().clamp_min(1).float()
                )
                output["ptv3_spatial_query_locs_source"] = (
                    "official_mtu3d_world_candidates_transformed_to_"
                    "accepted_zplusm_reference_agent_frame"
                )
            else:
                output = system.forward_from_point_cache(
                    fused_batch, point_cache, baseline_output=baseline
                )
            if adapter_kind in {
                "candidate_local_v32",
                "candidate_local_v33",
                "candidate_local_v34",
                "candidate_local_v44",
                "candidate_local_v60",
                "candidate_local_v105",
                "candidate_local_v108",
                "candidate_local_v152",
                "candidate_local_v170",
                "candidate_local_v173",
                "candidate_local_v171",
                "candidate_local_v178",
                "candidate_local_v182",
            } and task_adapter is not None and not args.shared_counterfactual_audit_v152:
                # Use exactly the point-free frozen task residual already
                # applied to ``baseline``.  Re-evaluating the task adapter on
                # a point-modified query would create a second, uncontrolled
                # point readout and break the shared-baseline comparison.
                ground_delta = baseline["mtu3d_task_ground_delta"]
                output["ground_logits"] = output["ground_logits"] + ground_delta
                output["og3d_logits"] = output["ground_logits"]
                if adapter_kind in {
                    "candidate_local_v171", "candidate_local_v178"
                }:
                    # The early-ground systems restore the complete shared baseline
                    # decision logits already; adding the task delta again
                    # would violate its exact-decision contract.
                    output["decision_logits"] = baseline["decision_logits"]
                else:
                    decision_delta = baseline["mtu3d_task_decision_delta"]
                    output["decision_logits"] = (
                        output["decision_logits"] + decision_delta
                    )
                output["nav3r_shared_point_free_task_delta"] = True
            if fusion_active:
                assert torch.equal(output["ground_logits"], bare_native_ground), "write-disabled point branch must equal the frozen baseline"
            if args.enable_v183_active_class_safe:
                output = apply_v183_active_class_safe_arbitration(
                    batch=fused_batch,
                    baseline_output=baseline,
                    point_output=output,
                    decision_index=current_decision_index,
                )
                last_v183_active_class_audit = {
                    "schema": str(output["nav3r_v183_rule_schema"]),
                    "decision_index": int(current_decision_index),
                    "accept_point_branch": bool(
                        output["nav3r_v183_accept_point_branch"].item()
                    ),
                    "online_choose_object": bool(
                        output["nav3r_v183_online_choose_object"].item()
                    ),
                    "active_top2_margin": float(
                        output["nav3r_v183_active_top2_margin"].item()
                    ),
                    "early_forced_frontier": bool(
                        output["nav3r_v183_early_forced_frontier"].item()
                    ),
                    "point_decision_prediction_changed": bool(
                        output[
                            "nav3r_v183_point_decision_prediction_changed"
                        ].item()
                    ),
                    "frontier_margin_safe": bool(
                        output["nav3r_v183_frontier_margin_safe"].item()
                    ),
                    "frontier_margin_threshold": float(
                        output["nav3r_v183_frontier_margin_threshold"]
                    ),
                    "decision_logits_exact_frozen_baseline": bool(
                        torch.equal(
                            output["decision_logits"], baseline["decision_logits"]
                        )
                    ),
                    "goal_coordinates_used": False,
                    "teacher_labels_used": False,
                    "navigation_outcomes_used": False,
                }
            expected_ground = system.logit_calibrator.ground(
                baseline["ground_logits"]
            )
            ground_difference = (output["ground_logits"] - expected_ground).abs()
            finite_ground_difference = ground_difference[
                torch.isfinite(ground_difference)
            ]
            output["nav3r_ground_max_abs_delta"] = (
                finite_ground_difference.max()
                if finite_ground_difference.numel()
                else ground_difference.new_zeros(())
            )
            output["nav3r_ground_argmax_equal"] = bool(
                torch.equal(
                    output["ground_logits"].argmax(dim=-1),
                    expected_ground.argmax(dim=-1),
                )
            )
            expected_decision = system.logit_calibrator.decision(
                baseline["decision_logits"]
            )
            difference = (output["decision_logits"] - expected_decision).abs()
            output["nav3r_decision_max_abs_delta"] = difference.max()
            output["nav3r_decision_argmax_equal"] = bool(
                torch.equal(
                    output["decision_logits"].argmax(dim=-1),
                    expected_decision.argmax(dim=-1),
                )
            )
            output["nav3r_point_branch_active"] = True
            output["nav3r_adapter_kind"] = adapter_kind
            output["nav3r_candidate_local_control_mode"] = (
                args.candidate_local_control_mode
            )
        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        assert bare_write_control.max_applied == 0.0
        # no identity head / rule D: MTU3D's frozen output is the final output unless P1 inserts a winner
        assert torch.equal(output["ground_logits"], bare_native_ground) and torch.equal(output["og3d_logits"], bare_native_ground)
        assert torch.equal(output["decision_logits"], bare_native_decision)
        # ---- P1 point-cloud proposals (fixed-geometry reconstruction, frozen features, train-fixed thresholds from the components json)
        p1_n_real = int(official_world_batch["real_obj_pad_masks"][0].sum().item())
        p1_winner = None
        p1_cache = nav3r_p1_control(point_cache, current_episode_identity, int(current_decision_index))
        if point_cache is not None:
            p1_winner, p1_audit = proposer.propose(p1_cache, point_reference_pose_c2w, current_goal_category, official_world_batch,
                                                   bare_native_ground[0].detach().float().cpu().tolist(), False,
                                                   episode_identity=current_episode_identity, decision_index=int(current_decision_index))
        else:
            p1_audit = dict(schema="nav3r-p1-point-proposal-audit/v1", reason="no_point_cache", n_proposals=0, winner=None, rule_d_fired=False)
        assert p1_audit.get("rule_d_fired") is False
        p1_audit["nav3r_p1_constants"] = nav3r_p1_constants
        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and not NAV3R_P1C.startswith("wrong_scene") and NAV3R_MH["prep_src"] is not None and str(current_goal_category).strip().lower() in ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor"):
            from scipy.spatial import cKDTree as _KD
            _feats = p1_cache["highres_backbone_features"]; _locs = point_cache["highres_point_locs"].detach().float().cpu().numpy()
            _gi = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"].index(str(current_goal_category).strip().lower())
            with torch.no_grad():
                _prob = torch.cat([torch.softmax(proposer.head(_feats[_i:_i + 131072].to(proposer.device).float()), -1)[:, _gi] for _i in range(0, int(_feats.shape[0]), 131072)]).float().cpu().numpy()
            _dm, _perm = _KD(NAV3R_MH["prep_agent"]).query(_locs, k=1)
            mh_protect_update(cumulative.points, NAV3R_MH["prep_src"][_perm], _prob, cumulative.step)
        gate = [float(v) for v in bare_native_ground[0].detach().float().cpu().tolist()]
        if p1_winner is not None:
            output = insert_winner(output, p1_winner, p1_n_real)
            gate = gate[:p1_n_real] + [100.0] + gate[p1_n_real:]
            p1_audit["inserted_index"] = p1_n_real
            assert torch.equal(output["ground_logits"][:, :p1_n_real], bare_native_ground[:, :p1_n_real]) and torch.equal(output["ground_logits"][:, p1_n_real + 1:], bare_native_ground[:, p1_n_real:])
            assert int(torch.argmax(output["decision_logits"])) == 1 and float(output["ground_logits"][0, p1_n_real]) == 100.0
        last_p1_audit = p1_audit
        last_gate = gate
        bare_audit = dict(schema="nav3r-e1p1-point-proposal-nav-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=bool(fusion_active), head_absent=True, rule_d_fired=False, write_disabled_verified=True,
            final_decision_exact_native=p1_winner is None, final_ground_exact_native=p1_winner is None,
            point_control=args.candidate_local_control_mode, p1_control=NAV3R_P1C, ws_donor=(NAV3R_WS.last if NAV3R_WS is not None else None),
            p1_proposal_inserted=p1_winner is not None, p1_reason=p1_audit.get("reason"), p1_n_proposals=int(p1_audit.get("n_proposals", 0)),
            p1_best_q=p1_audit.get("best_q"), p1_recon_fix=os.environ.get("NAV3R_RECON_FIX"), p1_backbone_state=p1_backbone_state,
            p1_theta_q=nav3r_p1_constants["theta_q"], p1_constants=nav3r_p1_constants,
            write_observation=bare_write_control.snapshot(), v132_anywhere=False, arbitration_enabled=False,
            frozen_versions_unchanged=True, no_gradient_graph=True, uses_goal_coordinates=False, uses_semantic_labels=False,
            redo_components_sha256='ac26da2ebcdf864c182aa800c9d9fa1732449fdf1f01312e3c39a0cdf7ab327b')
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\n")
        output["_nav3r_agent_frame_output"] = False
        return output

    from writeoff_control import WriteControl
    from p1_proposals_abl import PointProposer, insert_winner
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    assert args.policy == "nav3r_zplusm_mtu3d" and args.task_adapter is None and task_adapter is None
    assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
    assert system is not None and point_encoder is not None and not calibration
    assert not args.capture_training_cache and not args.shared_counterfactual_audit_v152
    assert not args.enable_v183_active_class_safe
    assert args.candidate_local_control_mode == bare_spec["ablation"]["point_control"]
    assert os.environ.get("NAV3R_RECON_FIX") == bare_spec["recon_fix"], (os.environ.get("NAV3R_RECON_FIX"), bare_spec["recon_fix"])
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        bare_parameters += list(point_encoder.parameters())
    p1_backbone_state = bare_spec["p1"]["backbone_state"]
    # S1: semantically fine-tuned point encoder (method component, from components json); loaded before the frozen-version snapshot
    point_encoder.backbone.load_state_dict(torch.load(p1_backbone_state, map_location="cpu", weights_only=False)["state"])
    point_encoder.eval()
    bare_versions = [p._version for p in bare_parameters]
    bare_write_control = WriteControl(system, disabled=True)
    p1_device = next(model.pq3d_stage2.parameters()).device
    proposer = PointProposer(bare_spec["p1"], p1_device)
    assert proposer.platt_a == float(bare_spec["platt"]["a"]) and proposer.platt_b == float(bare_spec["platt"]["b"]), "Platt a/b"
    assert proposer.theta_q == float(bare_spec["p1"]["theta_q"]) and proposer.tau == float(bare_spec["p1"]["tau"])
    assert proposer.minpts == int(bare_spec["p1"]["minpts"]) and proposer.max_proposals == int(bare_spec["p1"]["max_proposals"])
    assert proposer.persist == int(bare_spec["p1"]["persist"]) and proposer.persist_radius == float(bare_spec["p1"]["persist_radius_m"])
    nav3r_p1_constants = dict(theta_q=proposer.theta_q, tau=proposer.tau, minpts=proposer.minpts, max_proposals=proposer.max_proposals,
                              persist=proposer.persist, persist_radius_m=proposer.persist_radius,
                              platt_a=proposer.platt_a, platt_b=proposer.platt_b, memory_policy=bare_spec["memory_policy"]["name"])
    last_p1_audit = None
    last_gate = None
    NAV3R_P1C = os.environ["NAV3R_P1_CONTROL"]
    assert NAV3R_P1C == bare_spec["ablation"]["p1_control"] and NAV3R_P1C in ("none", "ptv3_zero", "feature_shuffle", "nogate", "wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    assert (NAV3R_P1C == "nogate") == (not bool(bare_spec["p1"].get("compare_mtu3d", True)))
    assert proposer.compare_mtu3d == bool(bare_spec["p1"].get("compare_mtu3d", True))

    def nav3r_p1_control(cache, identity, decision):
        # PAPER ABLATION: point-feature controls applied to the P1 input (and to the M5 protection, which reads the same features)
        if cache is None or NAV3R_P1C not in ("ptv3_zero", "feature_shuffle"):
            return cache
        c2 = dict(cache); f = cache["highres_backbone_features"]
        if NAV3R_P1C == "ptv3_zero":
            c2["highres_backbone_features"] = torch.zeros_like(f)
        else:
            g = torch.Generator(device="cpu"); g.manual_seed(int(hashlib.sha256(("fshuf|%s|%d" % (identity, decision)).encode()).hexdigest()[:15], 16))
            c2["highres_backbone_features"] = f[torch.randperm(int(f.shape[0]), generator=g).to(f.device)]
        return c2

    class NAV3R_WrongScene:
        # PAPER ABLATION wrong_scene_k: the encoded point map is replaced by the k-th donor (HM3D-train scene, same goal category,
        # matched decision index) placed relative to the current reference camera; donor choice depends only on identities
        def __init__(self, catalog_path, catalog_sha, rank):
            raw = open(catalog_path, "rb").read()
            assert hashlib.sha256(raw).hexdigest() == catalog_sha, "wrong-scene catalog sha256"
            self.cat = json.loads(raw)["categories"]; self.rank = int(rank); assert self.rank in (1, 2, 3)
            self.cache = {}; self.last = None

        def donor(self, identity, category):
            pool = self.cat[category]
            return sorted(pool, key=lambda e: hashlib.sha256(("nav3r-ws-donor-v1|%s|%s" % (identity, e["identity"])).encode()).hexdigest())[self.rank - 1]

        def substitute(self, package, ref_c2w, scene, identity, decision, category):
            import io
            e = self.donor(identity, str(category).strip().lower())
            assert e["scene"] != str(scene).split("/")[-1].split(".")[0], "donor from the current scene"
            d = e["decisions"][min(int(decision), len(e["decisions"]) - 1)]
            if d["file"] not in self.cache:
                raw = open(d["file"], "rb").read(); assert hashlib.sha256(raw).hexdigest() == d["file_sha256"], "donor file sha256"
                z = np.load(io.BytesIO(raw)); self.cache = {d["file"]: {k: z[k] for k in z.files}}
            z = self.cache[d["file"]]; ref = np.asarray(ref_c2w, np.float64)
            world = (z["points_rel"].astype(np.float64) @ ref[:3, :3].T + ref[:3, 3]).astype(np.float32)
            self.last = dict(donor_identity=e["identity"], donor_scene=e["scene"], donor_decision=int(d["decision"]), n_points=int(len(world)), current_decision=int(decision))
            return {"point_cloud_world": world, "point_colors_uint8": z["colors"], "point_confidence": z["conf"], "point_observation_count": z["obs"], "point_age": z["age"]}

    NAV3R_WS = None
    if NAV3R_P1C.startswith("wrong_scene"):
        NAV3R_WS = NAV3R_WrongScene(os.environ["NAV3R_WS_CATALOG"], os.environ["NAV3R_WS_CATALOG_SHA256"], int(NAV3R_P1C[-1]))
    model.stage2_runner = stage2_runner
    ready = {
        "type": "ready",
        "policy": args.policy,
        "device": str(device),
        "goal_coordinates_supported": False,
        "point_branch": args.policy == "nav3r_zplusm_mtu3d",
        "cpl_no_point_baseline_abstention": bool(
            args.allow_cpl_no_point_baseline_abstention
        ),
        "training_cache_capture": bool(args.capture_training_cache),
        "shared_counterfactual_audit_v152": bool(
            args.shared_counterfactual_audit_v152
        ),
        "target_free_point_runtime": bool(point_runtime_required),
        "adapter_used": args.policy == "nav3r_zplusm_mtu3d",
        "shared_task_adapter_used": task_adapter is not None,
        "shared_task_adapter": (
            {
                "path": str(args.task_adapter.resolve()),
                "sha256": sha256_file(args.task_adapter.resolve()),
                "schema": task_adapter_payload.get("schema"),
                "architecture": task_adapter_payload.get("architecture"),
                "selection_gate": task_adapter_payload.get("selection_gate"),
                "uses_points": False,
                "uses_goal_coordinates": False,
            }
            if task_adapter is not None and task_adapter_payload is not None
            else None
        ),
        "adapter_kind": adapter_kind,
        "v152_runtime_acceptance": v152_runtime_acceptance,
        "v166_runtime_acceptance": v166_runtime_acceptance,
        "v170_runtime_acceptance": v170_runtime_acceptance,
        "v173_runtime_acceptance": v173_runtime_acceptance,
        "v171_runtime_acceptance": v171_runtime_acceptance,
        "v178_runtime_acceptance": v178_runtime_acceptance,
        "v182_runtime_acceptance": v182_runtime_acceptance,
        "v183_runtime_acceptance": v183_runtime_acceptance,
        "v166_deployment_residual_policy": (
            {
                "schema": "nav3r-v166-conservative-deployment/v167",
                "candidate_multiplier": float(
                    args.v166_deployment_candidate_multiplier
                ),
                "type_multiplier": float(args.v166_deployment_type_multiplier),
                "decision_logits_required_exact_baseline": bool(
                    float(args.v166_deployment_type_multiplier) == 0.0
                ),
                "selection_uses_online_navigation_outcomes": False,
            }
            if adapter_kind == "candidate_local_v166"
            else None
        ),
        "adapter_report": (
            {
                "path": str(args.adapter_report.resolve()),
                "sha256": sha256_file(args.adapter_report.resolve()),
            }
            if args.adapter_report is not None
            else None
        ),
        "v170_fast_aggregate_report": (
            {
                "path": str(args.v170_fast_aggregate_report.resolve()),
                "sha256": sha256_file(args.v170_fast_aggregate_report.resolve()),
            }
            if args.v170_fast_aggregate_report is not None
            else None
        ),
        "v171_fast_aggregate_report": (
            {
                "path": str(args.v171_fast_aggregate_report.resolve()),
                "sha256": sha256_file(args.v171_fast_aggregate_report.resolve()),
            }
            if args.v171_fast_aggregate_report is not None
            else None
        ),
        "v172_runtime_acceptance": v172_runtime_acceptance,
        "v172_aggregate_report": (
            {
                "path": str(args.v172_aggregate_report.resolve()),
                "sha256": sha256_file(args.v172_aggregate_report.resolve()),
            }
            if args.v172_aggregate_report is not None
            else None
        ),
        "v178_aggregate_report": (
            {
                "path": str(args.v178_aggregate_report.resolve()),
                "sha256": sha256_file(args.v178_aggregate_report.resolve()),
            }
            if args.v178_aggregate_report is not None
            else None
        ),
        "v182_aggregate_report": (
            {
                "path": str(args.v182_aggregate_report.resolve()),
                "sha256": sha256_file(args.v182_aggregate_report.resolve()),
            }
            if args.v182_aggregate_report is not None
            else None
        ),
        "v183_mechanism_report": (
            {
                "path": str(args.v183_mechanism_report.resolve()),
                "sha256": sha256_file(args.v183_mechanism_report.resolve()),
            }
            if args.v183_mechanism_report is not None
            else None
        ),
        "candidate_local_control_mode": args.candidate_local_control_mode,
        "wrong_scene_bank": (
            {
                "path": str(args.wrong_scene_bank.resolve()),
                "sha256": sha256_file(args.wrong_scene_bank.resolve()),
                "row_count": len(wrong_scene_bank_rows),
                "scene_count": len(
                    {str(row["scene_id"]) for row in wrong_scene_bank_rows}
                ),
                "source_split": "train",
                "selection_uses_navigation_outcomes": False,
                "goal_coordinates_in_source_caches": False,
            }
            if args.wrong_scene_bank is not None
            else None
        ),
        "point_fusion_evidence_mode": (
            "matched_train_wrong_scene_candidate_local_memory"
            if wrong_scene_mode
            else "current_episode_candidate_local_memory"
            if args.policy == "nav3r_zplusm_mtu3d"
            else "none"
        ),
        "point_source_mode": (
            "raw_habitat_rgbd_accumulation"
            if args.candidate_local_control_mode == "raw_rgbd_ptv3"
            else "zplusm_reconstruction"
            if point_runtime_required
            else "none"
        ),
        "zplusm_runtime_used": bool(
            point_runtime_required
            and args.candidate_local_control_mode != "raw_rgbd_ptv3"
        ),
        "zplusm_rejection_state_policy": args.zplusm_rejection_state_policy,
        "architecture": observed,
        "checkpoint_report": checkpoint_report,
        "stage2_coordinate_frame": "official_world",
        "hashes": {
            "mtu3d_stage1": sha256_file(args.stage1_checkpoint),
            "mtu3d_stage2": sha256_file(args.stage2_checkpoint),
            "sonata": sha256_file(args.sonata_checkpoint),
            "adapter": (
                sha256_file(args.adapter)
                if args.policy == "nav3r_zplusm_mtu3d"
                else None
            ),
            "adapter_report": (
                sha256_file(args.adapter_report.resolve())
                if args.adapter_report is not None
                else None
            ),
            "shared_task_adapter": (
                sha256_file(args.task_adapter.resolve())
                if args.task_adapter is not None
                else None
            ),
            "fastsam": sha256_file(args.fastsam_checkpoint),
            "zplusm": sha256_file(args.zplusm_weights),
            "mvsplat": sha256_file(args.mvsplat_checkpoint),
            "mvsplat_config": sha256_file(args.mvsplat_config),
        },
    }
    emit(ready)

    preprocess = PTV3PreprocessConfig(
        grid_size_m=0.02,
        max_points=131_072,
        min_points=128,
        min_confidence=1.0e-5,
        confidence_percentile=float(os.environ.get("NAV3R_PTV3_CONF_PERCENTILE", "25.0")),  # memory fix (2026-09-21): env-controlled
        max_range_m=12.0,
    )

    preprocess = __import__("dataclasses").replace(preprocess, max_points=int(NAV3R_MH["spec"]["cap"]) + int(NAV3R_MH["spec"].get("coarse_cap", 0)))
    def update_point_branch(
        images: np.ndarray,
        depths: np.ndarray,
        poses: np.ndarray,
        *,
        commit_point_map: bool = True,
    ) -> dict[str, Any] | None:
        nonlocal point_cache_dirty
        nonlocal last_accepted_point_runtime, reconstruction_error
        nonlocal last_accepted_reconstruction_rgb
        nonlocal last_accepted_reconstruction_depth
        nonlocal last_accepted_reconstruction_pose
        nonlocal pending_last_accepted_anchor_rebootstrap
        if cumulative is None:
            return None
        raw_rgbd_control = (
            args.candidate_local_control_mode == "raw_rgbd_ptv3"
        )
        point_source_mode = (
            "raw_habitat_rgbd_accumulation"
            if raw_rgbd_control
            else "zplusm_reconstruction"
        )
        current_pose_key = geometry_pose_key(poses[-1])
        if current_pose_key in seen_geometry_pose_keys:
            runtime = dict(last_accepted_point_runtime or {})
            runtime.update(
                {
                    "zplusm_update_requested": False,
                    "zplusm_update_accepted": None,
                    "zplusm_update_skipped": True,
                    "zplusm_update_skipped_reason": (
                        "strict_duplicate_static_sensor_pose"
                    ),
                    "duplicate_pose_quantization_decimals": 5,
                    "retained_previous_point_cache": point_cache is not None,
                    "cumulative_points": int(len(cumulative.points)),
                    "point_source_mode": point_source_mode,
                    "point_update_accepted": None,
                    "point_map_commit_requested": bool(commit_point_map),
                    "zplusm_stream_state_advance_requested": False,
                    "zplusm_stream_state_advance_accepted": None,
                    "point_map_unchanged_exact": True,
                }
            )
            return runtime
        # Record every unique attempted pose, including a quality-gate failure:
        # repeating the same static observation cannot turn it into new
        # evidence and must not inflate either acceptance or rejection counts.
        seen_geometry_pose_keys.add(current_pose_key)
        current_depth = np.asarray(depths[-1], dtype=np.float32)
        valid_sensor_depth = (
            np.isfinite(current_depth)
            & (current_depth > 0.05)
            & (current_depth < 5.0)
        )
        valid_sensor_depth_count = int(valid_sensor_depth.sum())
        if valid_sensor_depth_count < args.minimum_scale_matches:
            runtime = dict(last_accepted_point_runtime or {})
            runtime.update(
                {
                    "zplusm_update_requested": False,
                    "zplusm_update_accepted": None,
                    "zplusm_update_skipped": True,
                    "zplusm_update_skipped_reason": (
                        "insufficient_valid_rgbd_depth_for_metric_update"
                    ),
                    "valid_sensor_depth_pixels": valid_sensor_depth_count,
                    "minimum_valid_sensor_depth_pixels": int(
                        args.minimum_scale_matches
                    ),
                    "retained_previous_point_cache": point_cache is not None,
                    "cumulative_points": int(len(cumulative.points)),
                    "point_source_mode": point_source_mode,
                    "point_update_accepted": None,
                    "point_map_commit_requested": bool(commit_point_map),
                    "zplusm_stream_state_advance_requested": False,
                    "zplusm_stream_state_advance_accepted": None,
                    "point_map_unchanged_exact": True,
                }
            )
            return runtime
        # A two-view reconstruction is a candidate update, not permission to
        # destroy an already valid cumulative map.  Keep the previous arrays
        # and PTv3 cache until the candidate clears the same 128-voxel gate
        # used by the released adapter.  CumulativeZPlusM._merge replaces its
        # arrays instead of mutating them, so retaining these references is an
        # atomic rollback for a rejected window.
        previous_points = cumulative.points
        previous_colors = cumulative.colors
        previous_confidence = cumulative.confidence
        previous_observation_count = cumulative.observation_count
        previous_last_observed_step = cumulative.last_observed_step
        previous_cumulative_step = cumulative.step
        (
            reconstruction_images,
            reconstruction_depths,
            reconstruction_poses,
            reconstruction_input_source,
        ) = select_zplusm_reconstruction_input(
            images=images,
            depths=depths,
            poses=poses,
            reconstruction_window_views=args.reconstruction_window_views,
            rejection_state_policy=(
                "reset_recent_pair"
                if raw_rgbd_control
                else args.zplusm_rejection_state_policy
            ),
            pending_last_accepted_anchor_rebootstrap=(
                pending_last_accepted_anchor_rebootstrap
            ),
            last_accepted_rgb=last_accepted_reconstruction_rgb,
            last_accepted_depth=last_accepted_reconstruction_depth,
            last_accepted_pose=last_accepted_reconstruction_pose,
        )
        input_translation_m, input_rotation_deg = relative_pose_motion(
            reconstruction_poses[0], reconstruction_poses[-1]
        )
        proactive_stream_reset_before_update = bool(
            not raw_rgbd_control
            and args.zplusm_rejection_state_policy
            == "reset_before_rotation_after_rejection"
            and input_translation_m < 0.05
            and input_rotation_deg >= 1.0
        )
        if proactive_stream_reset_before_update:
            # Stream3R's persistent hidden state is useful under translation,
            # but the audited HM3D-train traces show substantially more metric
            # drift during in-place turns.  Re-bootstrap the fixed recent pair
            # before such updates; the accepted cumulative point map remains.
            cumulative.reset_stream_session()
        transactional_stream_snapshot = None
        if (
            not raw_rgbd_control
            and args.zplusm_rejection_state_policy
            == "rollback_last_accepted_state"
        ):
            snapshot_stream_state = getattr(
                cumulative.provider, "snapshot_stream_state", None
            )
            if not callable(snapshot_stream_state):
                raise RuntimeError(
                    "rollback_last_accepted_state requires a transactional "
                    "ZPlusM stream provider"
                )
            transactional_stream_snapshot = snapshot_stream_state()
        try:
            zplusm_runtime = cumulative.update(
                reconstruction_images,
                depths[-1],
                poses[-1],
                reconstruction_poses,
                reconstruction_depths,
                commit_point_map=commit_point_map,
            )
            package = {
                "point_cloud_world": cumulative.points,
                "point_colors_uint8": cumulative.colors,
                "point_confidence": cumulative.confidence,
                "point_observation_count": cumulative.observation_count,
                "point_age": cumulative.age,
            }
            # Preflight with min_points=1 to measure low-quality candidates
            # without padding or lowering the formal 128-voxel safety floor.
            prepared = prepare_sonata_from_sim3_aligned_navr1_package(
                package,
                sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                reference_camera_c2w_opengl=poses[-1],
                config=replace(preprocess, min_points=1),
                normal_neighbors=16,
            )
            trusted_voxels = int(prepared["metadata"]["output_voxels"])
            if trusted_voxels < preprocess.min_points:
                raise ValueError(
                    f"Only {trusted_voxels} trusted voxels remain; at least "
                    f"{preprocess.min_points} are required"
                )
            zplusm_runtime = {
                **zplusm_runtime,
                "zplusm_input_views": int(len(reconstruction_images)),
                "reconstruction_input_source": reconstruction_input_source,
                "reconstruction_input_translation_m": input_translation_m,
                "reconstruction_input_rotation_deg": input_rotation_deg,
                "stream_session_reset_before_update": (
                    proactive_stream_reset_before_update
                ),
                "stream_session_reset_before_update_reason": (
                    "rotation_ge_1deg_with_translation_lt_0.05m"
                    if proactive_stream_reset_before_update
                    else None
                ),
                "zplusm_rejection_state_policy": (
                    args.zplusm_rejection_state_policy
                ),
                "decision_history_views_available": int(len(images)),
                "ptv3_trusted_points_before_voxelization": int(
                    prepared["metadata"]["trusted_points_before_voxelization"]
                ),
                "ptv3_trusted_voxels": trusted_voxels,
                "ptv3_minimum_trusted_voxels": int(preprocess.min_points),
                "point_source_mode": point_source_mode,
                "point_map_commit_requested": bool(commit_point_map),
                "point_update_accepted": (
                    True if commit_point_map else None
                ),
                "zplusm_update_accepted": (
                    None
                    if raw_rgbd_control or not commit_point_map
                    else True
                ),
                "zplusm_update_skipped": bool(
                    raw_rgbd_control or not commit_point_map
                ),
                "zplusm_update_skipped_reason": (
                    "raw_rgbd_ptv3_control"
                    if raw_rgbd_control
                    else "stream_state_advance_without_map_commit"
                    if not commit_point_map
                    else None
                ),
                "zplusm_update_rejected_reason": None,
                "zplusm_stream_state_advance_requested": bool(
                    not raw_rgbd_control and not commit_point_map
                ),
                "zplusm_stream_state_advance_accepted": (
                    True
                    if not raw_rgbd_control and not commit_point_map
                    else None
                ),
                "retained_previous_point_cache": bool(
                    not commit_point_map and point_cache is not None
                ),
                "raw_rgbd_update_accepted": (
                    True if raw_rgbd_control and commit_point_map else None
                ),
            }
            if not commit_point_map:
                # The recurrent Stream3R state consumed this observation, but
                # the cumulative map and the frozen PTv3 cache remain exactly
                # the last quality-accepted navigation state.
                point_map_unchanged_exact = bool(
                    cumulative.points is previous_points
                    and cumulative.colors is previous_colors
                    and cumulative.confidence is previous_confidence
                    and cumulative.observation_count is previous_observation_count
                    and cumulative.last_observed_step is previous_last_observed_step
                    and cumulative.step == previous_cumulative_step
                )
                if not point_map_unchanged_exact:
                    raise RuntimeError(
                        "state-only Stream3R advance mutated the cumulative map"
                    )
                zplusm_runtime.update(
                    {
                        "point_map_unchanged_exact": True,
                        "cumulative_step_before": int(previous_cumulative_step),
                        "cumulative_step_after": int(cumulative.step),
                    }
                )
                reconstruction_error = None
                return zplusm_runtime
            point_cache_dirty = True
            zplusm_runtime["ptv3_encoding_deferred_to_decision"] = True
            last_accepted_point_runtime = dict(zplusm_runtime)
            last_accepted_reconstruction_rgb = np.asarray(images[-1]).copy()
            last_accepted_reconstruction_depth = np.asarray(depths[-1]).copy()
            last_accepted_reconstruction_pose = np.asarray(poses[-1]).copy()
            pending_last_accepted_anchor_rebootstrap = False
            reconstruction_error = None
            return zplusm_runtime
        except Exception as error:
            cumulative.points = previous_points
            cumulative.colors = previous_colors
            cumulative.confidence = previous_confidence
            cumulative.observation_count = previous_observation_count
            cumulative.last_observed_step = previous_last_observed_step
            cumulative.step = previous_cumulative_step
            rolled_back_stream_session = False
            if transactional_stream_snapshot is not None:
                restore_stream_state = getattr(
                    cumulative.provider, "restore_stream_state", None
                )
                if not callable(restore_stream_state):
                    raise RuntimeError(
                        "transactional ZPlusM snapshot cannot be restored"
                    ) from error
                restore_stream_state(transactional_stream_snapshot)
                rolled_back_stream_session = True
            reset_stream_session = bool(
                not raw_rgbd_control
                and args.zplusm_rejection_state_policy
                in {
                    "reset_recent_pair",
                    "reset_last_accepted_anchor",
                    "reset_before_rotation_after_rejection",
                }
            )
            if reset_stream_session:
                cumulative.reset_stream_session()
            pending_last_accepted_anchor_rebootstrap = bool(
                not raw_rgbd_control
                and args.zplusm_rejection_state_policy
                == "reset_last_accepted_anchor"
            )
            rejected_reason = f"{type(error).__name__}: {error}"
            reconstruction_error = rejected_reason
            candidate_voxels = 0
            message = str(error)
            if message.startswith("Only ") and " trusted voxels remain" in message:
                try:
                    candidate_voxels = int(message.split()[1])
                except (IndexError, ValueError):
                    candidate_voxels = 0
            runtime = dict(last_accepted_point_runtime or {})
            runtime.update(cumulative.last_attempt_runtime)
            runtime.update(
                {
                    "zplusm_input_views": int(len(reconstruction_images)),
                    "reconstruction_input_source": reconstruction_input_source,
                    "reconstruction_input_translation_m": input_translation_m,
                    "reconstruction_input_rotation_deg": input_rotation_deg,
                    "stream_session_reset_before_update": (
                        proactive_stream_reset_before_update
                    ),
                    "stream_session_reset_before_update_reason": (
                        "rotation_ge_1deg_with_translation_lt_0.05m"
                        if proactive_stream_reset_before_update
                        else None
                    ),
                    "zplusm_rejection_state_policy": (
                        args.zplusm_rejection_state_policy
                    ),
                    "decision_history_views_available": int(len(images)),
                    "point_map_commit_requested": bool(commit_point_map),
                    "zplusm_update_accepted": (
                        None
                        if raw_rgbd_control or not commit_point_map
                        else False
                    ),
                    "zplusm_update_rejected_reason": rejected_reason,
                    "zplusm_update_skipped": bool(
                        raw_rgbd_control or not commit_point_map
                    ),
                    "zplusm_update_skipped_reason": (
                        "raw_rgbd_ptv3_control"
                        if raw_rgbd_control
                        else "stream_state_advance_quality_rejected_without_map_commit"
                        if not commit_point_map
                        else None
                    ),
                    "zplusm_stream_state_advance_requested": bool(
                        not raw_rgbd_control and not commit_point_map
                    ),
                    "zplusm_stream_state_advance_accepted": (
                        False
                        if not raw_rgbd_control and not commit_point_map
                        else None
                    ),
                    "stream_session_reset_after_rejection": reset_stream_session,
                    "stream_session_rolled_back_after_rejection": (
                        rolled_back_stream_session
                    ),
                    "last_accepted_anchor_available_after_rejection": bool(
                        last_accepted_reconstruction_pose is not None
                    ),
                    "next_attempt_uses_last_accepted_anchor": bool(
                        pending_last_accepted_anchor_rebootstrap
                        and last_accepted_reconstruction_pose is not None
                    ),
                    "candidate_ptv3_trusted_voxels": candidate_voxels,
                    "ptv3_minimum_trusted_voxels": int(preprocess.min_points),
                    "retained_previous_point_cache": point_cache is not None,
                    "cumulative_points": int(len(cumulative.points)),
                    "point_source_mode": point_source_mode,
                    "point_update_accepted": (
                        False if commit_point_map else None
                    ),
                    "raw_rgbd_update_accepted": (
                        False if raw_rgbd_control and commit_point_map else None
                    ),
                }
            )
            if not commit_point_map:
                runtime.update(
                    {
                        "point_map_unchanged_exact": bool(
                            cumulative.points is previous_points
                            and cumulative.colors is previous_colors
                            and cumulative.confidence is previous_confidence
                            and cumulative.observation_count
                            is previous_observation_count
                            and cumulative.last_observed_step
                            is previous_last_observed_step
                            and cumulative.step == previous_cumulative_step
                        ),
                        "cumulative_step_before": int(previous_cumulative_step),
                        "cumulative_step_after": int(cumulative.step),
                    }
                )
            return runtime

    def ensure_decision_point_cache(reference_pose: np.ndarray) -> None:
        """Encode frozen PTv3 exactly when a synchronized MTU3D decision needs it."""
        nonlocal point_cache, point_reference_pose_c2w, point_cache_dirty
        nonlocal last_accepted_point_runtime, last_pre_ptv3_coordinate_control
        if cumulative is None or len(cumulative.points) == 0:
            return
        if point_cache is not None and not point_cache_dirty:
            return
        package = {
            "point_cloud_world": cumulative.points,
            "point_colors_uint8": cumulative.colors,
            "point_confidence": cumulative.confidence,
            "point_observation_count": cumulative.observation_count,
            "point_age": cumulative.age,
        }
        if NAV3R_MH["spec"]["kind"] == "twotier" and NAV3R_MH["coarse"] is not None and len(NAV3R_MH["coarse"]["points"]):
            _cs = NAV3R_MH["coarse"]; _cv = NAV3R_MH["spec"]["coarse_voxel"]
            _fine_c = np.unique(_mh_vkeys(cumulative.points, _cv)) if len(cumulative.points) else np.empty(0, np.int64)
            _m = ~np.isin(_mh_vkeys(_cs["points"], _cv), _fine_c)
            _cage = (cumulative.step - 1 - _cs["last"][_m]).clip(min=0).astype(np.float32)
            package = {"point_cloud_world": np.concatenate((cumulative.points, _cs["points"][_m])), "point_colors_uint8": np.concatenate((cumulative.colors, _cs["colors"][_m])),
                       "point_confidence": np.concatenate((cumulative.confidence, _cs["conf"][_m])), "point_observation_count": np.concatenate((cumulative.observation_count, _cs["obs"][_m])),
                       "point_age": np.concatenate((cumulative.age, _cage))}
        if NAV3R_WS is not None:
            package = NAV3R_WS.substitute(package, np.asarray(reference_pose, dtype=np.float32), str(current_scene_id), str(current_episode_identity), int(current_decision_index), str(current_goal_category))
        prepared = prepare_sonata_from_sim3_aligned_navr1_package(
            package,
            sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
            reference_camera_c2w_opengl=np.asarray(
                reference_pose, dtype=np.float32
            ),
            config=preprocess,
            normal_neighbors=16,
        )
        NAV3R_MH["prep_src"] = np.asarray(prepared["source_indices"], np.int64); NAV3R_MH["prep_agent"] = np.asarray(prepared["agent_coord"], np.float32)
        point_input = numpy_ptv3_to_torch(prepared, device=device)
        last_pre_ptv3_coordinate_control = None
        if args.candidate_local_control_mode in PRE_PTV3_COORDINATE_CONTROL_MODES:
            point_input, last_pre_ptv3_coordinate_control = (
                apply_pre_ptv3_coordinate_control(
                    point_input,
                    mode=args.candidate_local_control_mode,
                    identity=(
                        f"{current_scene_id}|{current_episode_identity}|"
                        f"decision={current_decision_index}|points={len(point_input['batch'])}"
                    ),
                )
            )
        with torch.inference_mode():
            if point_encoder is None:
                raise RuntimeError("point encoder was not initialized")
            cache = point_encoder.encode_frozen_backbone(point_input)
        point_cache = {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in cache.items()
        }
        point_reference_pose_c2w = np.asarray(
            reference_pose, dtype=np.float32
        ).copy()
        point_cache_dirty = False
        if last_accepted_point_runtime is not None:
            last_accepted_point_runtime = {
                **last_accepted_point_runtime,
                "ptv3_encoding_deferred_to_decision": False,
                "ptv3_encoded_at_decision": True,
                "ptv3_decision_reference_voxels": int(
                    prepared["metadata"]["output_voxels"]
                ),
            }

    for line in sys.stdin:
        try:
            request = json.loads(line)
            request_type = request.get("type")
            if request_type == "close":
                emit({"type": "closed"})
                break
            if request_type == "reset":
                model.reset()
                point_cache = None
                point_reference_pose_c2w = None
                point_cache_dirty = False
                last_accepted_point_runtime = None
                last_point_attempt_runtime = None
                reconstruction_attempted_updates = 0
                reconstruction_accepted_updates = 0
                reconstruction_rejected_updates = 0
                last_pre_ptv3_coordinate_control = None
                last_accepted_reconstruction_rgb = None
                last_accepted_reconstruction_depth = None
                last_accepted_reconstruction_pose = None
                pending_last_accepted_anchor_rebootstrap = False
                reconstruction_error = None
                seen_geometry_pose_keys.clear()
                pending_capture_path = None
                pending_capture_metadata = None
                last_capture_result = None
                last_wrong_scene_control = None
                last_shared_counterfactual_audit = None
                current_episode_identity = str(request.get("episode_identity", ""))
                current_scene_id = str(request.get("scene_id", ""))
                current_goal_category = ""
                current_decision_index = -1
                if cumulative is not None:
                    cumulative.reset()
                emit(
                    {
                        "type": "reset",
                        "episode_identity": request.get("episode_identity"),
                        "scene_id": current_scene_id,
                    }
                )
                continue
            if request_type not in ("decide", "scan_update"):
                raise ValueError(f"unsupported request type: {request_type}")
            started = time.perf_counter()
            npz_path = Path(request["observation_npz"])
            with np.load(npz_path, allow_pickle=False) as data:
                images = np.asarray(data["rgb"], dtype=np.uint8)
                depths = np.asarray(data["depth"], dtype=np.float32)
                poses = np.asarray(data["sensor_pose_c2w"], dtype=np.float32)
                agent_positions = np.asarray(data["agent_position"], dtype=np.float32)
            geometry_update_requested = bool(request.get("update_geometry", True))
            commit_point_map = bool(request.get("commit_point_map", True))
            if request_type == "decide" and not commit_point_map:
                raise ValueError("decision requests must commit requested geometry")
            capture_limit_reached = bool(
                args.capture_training_cache
                and args.maximum_training_cache_decisions > 0
                and current_decision_index
                >= args.maximum_training_cache_decisions - 1
            )
            if geometry_update_requested and not capture_limit_reached:
                zplusm_runtime = update_point_branch(
                    images,
                    depths,
                    poses,
                    commit_point_map=commit_point_map,
                )
                last_point_attempt_runtime = (
                    dict(zplusm_runtime) if zplusm_runtime is not None else None
                )
                accepted_flag = (
                    zplusm_runtime.get("zplusm_update_accepted")
                    if zplusm_runtime is not None
                    else None
                )
                if isinstance(accepted_flag, bool):
                    reconstruction_attempted_updates += 1
                    if accepted_flag:
                        reconstruction_accepted_updates += 1
                    else:
                        reconstruction_rejected_updates += 1
            else:
                zplusm_runtime = dict(last_accepted_point_runtime or {})
                zplusm_runtime.update(
                    {
                        "zplusm_update_requested": False,
                        "zplusm_update_skipped_reason": (
                            "training_cache_decision_limit_reached"
                            if capture_limit_reached
                            else "current RGB-D was already accumulated by scan_update"
                        ),
                        "retained_previous_point_cache": point_cache is not None,
                    }
                )
            if request_type == "scan_update":
                emit(
                    {
                        "type": "scan_update",
                        "scan_index": int(request["scan_index"]),
                        "navigation_decision_invoked": False,
                        "goal_category_used": False,
                        "goal_coordinates_used": False,
                        "point_branch_active": bool(
                            point_runtime_required
                            and cumulative is not None
                            and len(cumulative.points) > 0
                        ),
                        "point_map_commit_requested": bool(commit_point_map),
                        "zplusm_runtime": zplusm_runtime,
                        "zplusm_error": reconstruction_error,
                        "worker_seconds": float(time.perf_counter() - started),
                    }
                )
                continue
            # Bind the current request identity before deferred PTv3 encoding.
            # Pre-PTv3 coordinate interventions and v166's forced-scan rule
            # must use this decision, never the previous decision's index.
            current_goal_category = str(request.get("goal_category", ""))
            current_decision_index = int(request["decision_index"])
            if point_runtime_required:
                ensure_decision_point_cache(poses[-1])
            no_point_baseline_abstention = bool(
                args.policy == "nav3r_zplusm_mtu3d" and point_cache is None
            )
            no_point_baseline_abstention_reason = (
                (zplusm_runtime or {}).get(
                    "zplusm_update_rejected_reason", "no accepted reconstruction"
                )
                if no_point_baseline_abstention
                else None
            )
            if (
                no_point_baseline_abstention
                and not args.allow_cpl_no_point_baseline_abstention
            ):
                raise RuntimeError(
                    "ZPlusM/PTv3 has no quality-gated point cache before a "
                    f"navigation decision: {no_point_baseline_abstention_reason}"
                )
            states = [
                _agent_state(pose, position)
                for pose, position in zip(poses, agent_positions)
            ]
            frontiers = np.asarray(request["frontiers_world"], dtype=np.float32).reshape(-1, 3)
            deterministic_seed = int.from_bytes(
                hashlib.sha256(
                    f"{current_episode_identity}|{int(request['decision_index'])}".encode(
                        "utf-8"
                    )
                ).digest()[:4],
                "little",
            )
            random.seed(deterministic_seed)
            np.random.seed(deterministic_seed)
            torch.manual_seed(deterministic_seed)
            torch.cuda.manual_seed_all(deterministic_seed)
            capture_this_decision = bool(
                args.capture_training_cache
                and (
                    args.maximum_training_cache_decisions == 0
                    or int(request["decision_index"])
                    < args.maximum_training_cache_decisions
                )
            )
            if capture_this_decision:
                if not request.get("training_cache_path"):
                    raise ValueError(
                        "capture mode requires a per-decision training_cache_path"
                    )
                pending_capture_path = Path(request["training_cache_path"])
                pending_capture_metadata = {
                    "episode_identity_sha256": current_episode_identity,
                    "decision_index": int(request["decision_index"]),
                    "split": str(request.get("split", "")),
                }
            try:
                result = model.decision(
                    list(images),
                    list(depths),
                    states,
                    list(frontiers),
                    str(request.get("goal_prompt", request["goal_category"])),
                    int(request["decision_index"]),
                    return_details=True,
                )
            finally:
                pending_capture_path = None
                pending_capture_metadata = None
            target, is_object, details = result
            details["nav3r_point_branch_active"] = bool(
                args.policy == "nav3r_zplusm_mtu3d" and point_cache is not None
            )
            details["nav3r_no_point_baseline_abstention"] = bool(
                no_point_baseline_abstention
            )
            details["nav3r_no_point_baseline_abstention_reason"] = (
                no_point_baseline_abstention_reason
            )
            details["nav3r_no_point_exact_baseline_code_path"] = bool(
                no_point_baseline_abstention
                and args.allow_cpl_no_point_baseline_abstention
            )
            details["nav3r_no_point_goal_coordinates_used"] = False
            details["nav3r_no_point_teacher_labels_used"] = False
            details["nav3r_no_point_navigation_outcomes_used"] = False
            details["official_goal_category"] = str(request["goal_category"])
            details["goal_prompt"] = str(
                request.get("goal_prompt", request["goal_category"])
            )
            details["sensor_rgbd_view_count"] = int(len(images))
            details["training_cache_capture"] = last_capture_result
            details["wrong_scene_control"] = last_wrong_scene_control
            details["shared_counterfactual_audit_v152"] = (
                last_shared_counterfactual_audit
            )
            details["pre_ptv3_coordinate_control"] = (
                last_pre_ptv3_coordinate_control
            )
            details["v166_joint_action_audit"] = (
                system.point_memory_adapter.last_forward_audit()
                if adapter_kind == "candidate_local_v166" and system is not None
                else None
            )
            details["v170_early_token_srt_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v170" and system is not None
                else None
            )
            details["v173_instruction_early_token_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v173" and system is not None
                else None
            )
            details["v171_early_token_ground_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v171" and system is not None
                else None
            )
            details["v172_onpolicy_trust_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v172" and system is not None
                else None
            )
            details["v178_early_quality_gate_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v178" and system is not None
                else None
            )
            details["v182_layer34_quality_gate_audit"] = (
                system.point_memory_adapter.audit()
                if adapter_kind == "candidate_local_v182"
                and system is not None
                and not no_point_baseline_abstention
                else None
            )
            details["v183_active_class_safe_audit"] = last_v183_active_class_audit
            details["gate_ground_logits"] = last_gate
            details["p1_audit"] = last_p1_audit
            emit(
                {
                    "type": "decision",
                    "target_world": np.asarray(target, dtype=float).tolist(),
                    "is_object_target": bool(is_object),
                    "details": details,
                    "zplusm_runtime": zplusm_runtime,
                    "zplusm_error": reconstruction_error,
                    "worker_seconds": float(time.perf_counter() - started),
                    "goal_coordinates_used": False,
                }
            )
        except Exception as error:
            import traceback

            traceback.print_exc(file=sys.stderr)
            emit(
                {
                    "type": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "goal_coordinates_used": False,
                }
            )


if __name__ == "__main__":
    main()
