"""Deployment-visible active-class safety arbitration for v183.

V183 keeps the complete frozen-v182 early PTv3 path: candidate-local point
tokens are still injected once after MTU3D layer 3 and consumed by frozen
layer 4 and the original heads.  This module does not add a post-logit point
residual.  It chooses, per online decision, between the complete early-fused
v182 output and the exact point-free MTU3D+task-adapter baseline.

The rule was selected only from the official HM3D-train held-out mechanism
probe.  It reads deployment-visible state only: the zero-based decision index,
the frozen baseline decision logits, candidate topology and the frozen
baseline active-class top-2 margin.  It never reads teacher labels, navigation
outcomes, target coordinates, or future reconstruction state.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from .mtu3d_ptv3_joint_action_fusion_v166 import (
    _masked_top2_margin,
    online_mtu3d_candidate_class_mask,
)


V183_RULE_SCHEMA = "nav3r-v183-active-class-safe-early-fusion/v1"
V183_FRONTIER_MARGIN_THRESHOLD = 0.025
V183_LAST_FORCED_FRONTIER_DECISION_INDEX = 3


def validate_v183_mechanism_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on the immutable HM3D-train held-out mechanism evidence."""

    if report.get("schema") != "nav3r-v182-heldout-active-class-risk-analysis/v1":
        raise RuntimeError("v183 mechanism-report schema mismatch")
    if not (
        report.get("role") == "official_hm3d_train_heldout_mechanism_diagnosis"
        and report.get("formal_hm3d_val_touched") is False
        and int(report.get("record_count", -1)) == 1758
        and int(report.get("scene_count", -1)) == 29
    ):
        raise RuntimeError("v183 mechanism-report data scope drifted")
    integrity = report.get("integrity") or {}
    if not (
        integrity.get("three_conditions_exactly_present") is True
        and integrity.get("active_candidate_predictions_reproduced") is True
        and integrity.get("ptv3_zero_exact_baseline_every_record") is True
        and integrity.get("v183_rule_replays_force_baseline_on_decision_prediction_change")
        is True
    ):
        raise RuntimeError("v183 mechanism-report integrity failed")
    mechanism = report.get("mechanism_acceptance") or {}
    if not (
        mechanism.get("forced_frontier_abstention_supported") is True
        and mechanism.get("ptv3_zero_exact_baseline_every_record") is True
    ):
        raise RuntimeError("v183 forced-frontier mechanism was not supported")
    replay = (report.get("predeclared_rule_replays") or {}).get(
        "abstain_early_object_open_late_frontier_margin_at_least_0.025"
    ) or {}
    bootstrap = replay.get("scene_cluster_bootstrap") or {}
    if not (
        abs(float(replay.get("open_rate", -1.0)) - 0.6467576791808873) < 1e-12
        and int(replay.get("rescue", -1)) == 11
        and int(replay.get("harm", -1)) == 0
        and float(replay.get("gain_over_baseline", -1.0)) > 0.0
        and float(bootstrap.get("ci95_low", -1.0)) > 0.0
        and int(bootstrap.get("scene_count", -1)) == 29
    ):
        raise RuntimeError("v183 selected safe-rule replay drifted or failed")
    return {
        "schema": "nav3r-v183-active-class-safe-runtime-acceptance/v1",
        "underlying_early_fusion": "frozen_v182_layer3_to_layer4",
        "formal_hm3d_validation_used_for_rule_selection": False,
        "mechanism_scene_count": 29,
        "mechanism_record_count": 1758,
        "first_four_decisions_exact_baseline": True,
        "late_object_branch_open": True,
        "late_frontier_minimum_baseline_margin": V183_FRONTIER_MARGIN_THRESHOLD,
        "point_decision_class_change_rejected": True,
        "decision_logits_exact_frozen_baseline": True,
        "teacher_labels_used_at_deployment": False,
        "goal_coordinates_used": False,
        "mechanism_replay_rescue": 11,
        "mechanism_replay_harm": 0,
        "mechanism_replay_ci95_low": float(bootstrap["ci95_low"]),
    }


def _required_tensor(
    container: Mapping[str, Any], key: str, *, ndim: int | None = None
) -> torch.Tensor:
    value = container.get(key)
    if not torch.is_tensor(value):
        raise KeyError(f"v183 requires tensor {key}")
    if ndim is not None and value.ndim != ndim:
        raise ValueError(
            f"v183 {key} must have ndim={ndim}, observed shape={tuple(value.shape)}"
        )
    return value


def apply_v183_active_class_safe_arbitration(
    *,
    batch: Mapping[str, Any],
    baseline_output: Mapping[str, Any],
    point_output: Mapping[str, Any],
    decision_index: int | torch.Tensor,
) -> dict[str, Any]:
    """Choose the full early-fused branch or the exact frozen baseline.

    The first four navigation decisions are always the exact baseline.  Later
    object decisions may use the full v182 early-fusion result.  Later frontier
    decisions may use it only when the frozen baseline active-class top-2
    margin is at least 0.025.  A v182 decision-class prediction change rejects
    the point branch, and the published decision logits are always the exact
    frozen baseline tensor.
    """

    valid = _required_tensor(batch, "query_pad_masks", ndim=2).bool()
    is_object = _required_tensor(batch, "real_obj_pad_masks", ndim=2).bool()
    if valid.shape != is_object.shape:
        raise ValueError("v183 candidate validity/topology shapes differ")

    baseline_ground = _required_tensor(
        baseline_output, "ground_logits", ndim=2
    )
    baseline_decision = _required_tensor(
        baseline_output, "decision_logits", ndim=2
    )
    point_ground = _required_tensor(point_output, "ground_logits", ndim=2)
    point_decision = _required_tensor(point_output, "decision_logits", ndim=2)
    if baseline_ground.shape != point_ground.shape or baseline_ground.shape != valid.shape:
        raise ValueError("v183 ground/candidate shapes differ")
    if baseline_decision.shape != point_decision.shape:
        raise ValueError("v183 decision-logit shapes differ")

    index = torch.as_tensor(
        decision_index, dtype=torch.long, device=baseline_ground.device
    ).reshape(-1)
    if index.numel() == 1 and baseline_ground.shape[0] != 1:
        index = index.expand(baseline_ground.shape[0])
    if index.shape[0] != baseline_ground.shape[0]:
        raise ValueError("v183 decision-index batch shape drifted")

    active, choose_object = online_mtu3d_candidate_class_mask(
        baseline_decision,
        is_object,
        valid,
        index,
        minimum_object_decision_index=V183_LAST_FORCED_FRONTIER_DECISION_INDEX,
    )
    active_margin = _masked_top2_margin(baseline_ground, active).reshape(-1)
    point_decision_prediction_changed = (
        point_decision.argmax(dim=-1) != baseline_decision.argmax(dim=-1)
    )
    early_forced_frontier = index <= V183_LAST_FORCED_FRONTIER_DECISION_INDEX
    frontier_margin_safe = active_margin >= V183_FRONTIER_MARGIN_THRESHOLD
    accept_point = (
        ~early_forced_frontier
        & ~point_decision_prediction_changed
        & (choose_object.bool() | frontier_margin_safe)
    )

    output = dict(point_output)
    selected_ground = torch.where(
        accept_point[:, None], point_ground, baseline_ground
    )
    output["ground_logits"] = selected_ground
    output["og3d_logits"] = selected_ground
    # Preserve the exact tensor, not merely the same argmax or probability.
    output["decision_logits"] = baseline_decision
    output["nav3r_v183_accept_point_branch"] = accept_point
    output["nav3r_v183_active_candidate_mask"] = active
    output["nav3r_v183_active_top2_margin"] = active_margin
    output["nav3r_v183_online_choose_object"] = choose_object.bool()
    output["nav3r_v183_early_forced_frontier"] = early_forced_frontier
    output["nav3r_v183_point_decision_prediction_changed"] = (
        point_decision_prediction_changed
    )
    output["nav3r_v183_frontier_margin_safe"] = frontier_margin_safe
    output["nav3r_v183_rule_schema"] = V183_RULE_SCHEMA
    output["nav3r_v183_frontier_margin_threshold"] = (
        V183_FRONTIER_MARGIN_THRESHOLD
    )
    output["nav3r_v183_goal_coordinates_used"] = False
    output["nav3r_v183_teacher_labels_used"] = False
    output["nav3r_v183_navigation_outcomes_used"] = False
    return output
