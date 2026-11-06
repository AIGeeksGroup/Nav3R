#!/usr/bin/env python3
"""Audit and pair the preregistered v183 identity-fresh 66-episode panel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = {
    "success_010m": True,
    "success_025m": True,
    "spl_010m": True,
    "spl_025m": True,
    "soft_spl": True,
    "final_dtg_m": False,
    "collision_per_action_rate": False,
}
BOOTSTRAP_SEED = 2026082302
BOOTSTRAP_SAMPLES = 100_000


def records_under(path: Path, expected: int) -> list[dict[str, Any]]:
    files = sorted(path.rglob("records_*.jsonl"))
    rows = [
        json.loads(line)
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(files) != 4 or len(rows) != expected:
        raise RuntimeError(
            f"{path}: expected four shards/{expected} rows, "
            f"found {len(files)}/{len(rows)}"
        )
    return rows


def metric_value(row: dict[str, Any], name: str) -> float:
    result = float(row[name])
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite {name}")
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        name: mean(metric_value(row, name) for row in rows) for name in METRICS
    }


def scene_bootstrap(
    pairs: list[dict[str, Any]], metric: str, larger_is_better: bool
) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    direction = 1.0 if larger_is_better else -1.0
    episode_benefits: list[float] = []
    for pair in pairs:
        benefit = direction * (
            pair["correct"][metric] - pair["baseline"][metric]
        )
        episode_benefits.append(benefit)
        by_scene[pair["scene_id"]].append(benefit)
    scene_ids = sorted(by_scene)
    scene_values = np.asarray(
        [mean(by_scene[scene]) for scene in scene_ids], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(
        0, len(scene_values), size=(BOOTSTRAP_SAMPLES, len(scene_values))
    )
    distribution = scene_values[indices].mean(axis=1)
    positive = sum(value > 1.0e-12 for value in episode_benefits)
    negative = sum(value < -1.0e-12 for value in episode_benefits)
    return {
        "larger_is_better": larger_is_better,
        "benefit_episode_micro": float(mean(episode_benefits)),
        "benefit_scene_macro": float(scene_values.mean()),
        "scene_cluster_bootstrap_ci95": [
            float(np.quantile(distribution, 0.025)),
            float(np.quantile(distribution, 0.975)),
        ],
        "episode_direction": {
            "positive": positive,
            "ties": len(episode_benefits) - positive - negative,
            "negative": negative,
        },
        "scene_count": len(scene_ids),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
    }


def first_sequence_difference(left: list[Any], right: list[Any]) -> int | None:
    for index, (lhs, rhs) in enumerate(zip(left, right)):
        if lhs != rhs:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def primitive_action_sequence(row: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Compare executed actions, excluding condition-specific runtime metadata."""

    return [
        (
            int(action["step"]),
            str(action["phase"]),
            str(action["action"]),
            bool(action["collision"]),
        )
        for action in row.get("action_trace") or []
    ]


def action_zplusm_updates(row: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for action in row.get("action_trace") or []:
        response = (
            action.get("scan_update")
            if action.get("phase") == "initial_scan"
            else action.get("navigation_point_update")
        )
        runtime = (response or {}).get("zplusm_runtime") or {}
        if runtime.get("zplusm_update_accepted") is not None:
            result.append(runtime)
    return result


def rejection_reason_class(runtime: dict[str, Any]) -> str:
    raw = str(
        runtime.get("zplusm_update_rejected_reason")
        or runtime.get("zplusm_update_skipped_reason")
        or "unspecified"
    )
    if "metric residual gate failed" in raw:
        return "metric_residual_gate_failed"
    if "scale matches" in raw:
        return "insufficient_rgbd_scale_matches"
    if "trusted voxel" in raw:
        return "insufficient_trusted_voxels"
    return raw.split(":", 1)[0][:160]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        selection.get("schema")
        == "nav3r-hm3d-objectnav-selection/v183-identity-fresh66"
        and selection.get("selection_sha256")
        == "b6d0521aeb21a3d88b8750c5d2e0a08437f4497862613d58797752515a8a6ac0"
        and selection.get("navigation_metrics_read_or_used") is False
        and selection.get("navigation_metric_fields_copied_to_output") is False
        and int(selection.get("episode_count", -1)) == 66
        and int(selection.get("unique_scene_count", -1)) == 14
    ):
        raise RuntimeError("v183 identity-fresh selection drifted")
    if not (
        prereg.get("schema")
        == "nav3r-objectnav-v183-identity-fresh66-preregistration/v1"
        and prereg.get("created_before_objectnav_outcomes") is True
        and prereg.get("conditions") == ["baseline", "correct"]
        and prereg.get("selection_internal_sha256")
        == selection["selection_sha256"]
        and int(prereg.get("episode_count", -1)) == 66
        and int(prereg.get("scene_count", -1)) == 14
    ):
        raise RuntimeError("v183 fresh66 preregistration drifted")

    expected = 66
    arms = {
        "baseline": records_under(args.root / "baseline", expected),
        "correct": records_under(args.root / "correct", expected),
    }
    selected_ids = {str(row["identity_sha256"]) for row in selection["episodes"]}
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for label, rows in arms.items():
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        indexed[label] = {str(row["identity_sha256"]): row for row in rows}
        if len(indexed[label]) != expected or set(indexed[label]) != selected_ids:
            raise RuntimeError(f"{label}: identity pairing/selection drift")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")

    counters = {
        "decision_count": 0,
        "accepted_point_decision_count": 0,
        "early_exact_baseline_decision_count": 0,
        "late_object_decision_count": 0,
        "late_frontier_decision_count": 0,
        "late_frontier_low_margin_rejection_count": 0,
        "decision_prediction_change_rejection_count": 0,
        "accepted_ground_argmax_change_count": 0,
        "accepted_ground_nonzero_delta_count": 0,
        "zplusm_observation_count": 0,
        "zplusm_accepted_count": 0,
    }
    gate_values: list[float] = []
    depth_p90: list[float] = []
    full_update_attempts = 0
    full_update_accepted = 0
    full_update_rejection_reasons: Counter[str] = Counter()
    for row in arms["correct"]:
        if row.get("point_adapter_kind") != "candidate_local_v182":
            raise RuntimeError("v183 must use the frozen v182 early-fusion adapter")
        acceptance = row.get("v183_runtime_acceptance") or {}
        if not (
            acceptance.get("schema")
            == "nav3r-v183-active-class-safe-runtime-acceptance/v1"
            and acceptance.get("first_four_decisions_exact_baseline") is True
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and acceptance.get("teacher_labels_used_at_deployment") is False
            and acceptance.get("goal_coordinates_used") is False
            and float(
                acceptance.get("late_frontier_minimum_baseline_margin", -1.0)
            )
            == 0.025
        ):
            raise RuntimeError("v183 runtime acceptance drifted")
        for runtime in action_zplusm_updates(row):
            full_update_attempts += 1
            accepted = runtime.get("zplusm_update_accepted") is True
            full_update_accepted += int(accepted)
            if not accepted:
                full_update_rejection_reasons[rejection_reason_class(runtime)] += 1
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            audit = details.get("v183_active_class_safe_audit") or {}
            if not (
                audit.get("schema")
                == "nav3r-v183-active-class-safe-early-fusion/v1"
                and audit.get("decision_logits_exact_frozen_baseline") is True
                and audit.get("goal_coordinates_used") is False
                and audit.get("teacher_labels_used") is False
                and audit.get("navigation_outcomes_used") is False
            ):
                raise RuntimeError("v183 per-decision safety contract failed")
            index = int(audit["decision_index"])
            opened = bool(audit["accept_point_branch"])
            choose_object = bool(audit["online_choose_object"])
            margin = float(audit["active_top2_margin"])
            prediction_changed = bool(audit["point_decision_prediction_changed"])
            if index <= 3:
                counters["early_exact_baseline_decision_count"] += 1
                if opened or audit.get("early_forced_frontier") is not True:
                    raise RuntimeError("v183 changed a forced-frontier decision")
            elif choose_object:
                counters["late_object_decision_count"] += 1
            else:
                counters["late_frontier_decision_count"] += 1
                if margin < 0.025:
                    counters["late_frontier_low_margin_rejection_count"] += 1
                    if opened:
                        raise RuntimeError("v183 opened an unsafe frontier margin")
            if prediction_changed:
                counters["decision_prediction_change_rejection_count"] += 1
                if opened:
                    raise RuntimeError("v183 opened after decision-class prediction change")
            if opened:
                counters["accepted_point_decision_count"] += 1
                counters["accepted_ground_argmax_change_count"] += int(
                    details.get("nav3r_ground_argmax_equal") is False
                )
                counters["accepted_ground_nonzero_delta_count"] += int(
                    float(details.get("nav3r_ground_max_abs_delta", 0.0)) > 0.0
                )
            counters["decision_count"] += 1
            gate = (
                (details.get("v182_layer34_quality_gate_audit") or {})
                .get("gate_audit", {})
                .get("mean_abs_gate")
            )
            gate = float(gate)
            if not math.isfinite(gate) or not 0.0 <= gate <= 1.0:
                raise RuntimeError("underlying v182 quality gate is invalid")
            gate_values.append(gate)
            runtime = decision.get("zplusm_runtime") or {}
            if runtime:
                counters["zplusm_observation_count"] += 1
                counters["zplusm_accepted_count"] += int(
                    runtime.get("zplusm_update_accepted") is True
                )
                if runtime.get("metric_depth_error_p90_m") is not None:
                    depth_p90.append(float(runtime["metric_depth_error_p90_m"]))
    if (
        counters["decision_count"] < 1
        or counters["accepted_point_decision_count"] < 1
        or counters["early_exact_baseline_decision_count"] != 4 * expected
    ):
        raise RuntimeError("v183 did not exercise the preregistered branches")

    pairs: list[dict[str, Any]] = []
    exact_action_trajectories = 0
    first_action_divergences: list[int] = []
    for identity in sorted(selected_ids):
        baseline = indexed["baseline"][identity]
        correct = indexed["correct"][identity]
        divergence = first_sequence_difference(
            primitive_action_sequence(baseline), primitive_action_sequence(correct)
        )
        if divergence is None:
            exact_action_trajectories += 1
        else:
            first_action_divergences.append(divergence)
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": baseline["scene_id"],
                "episode_id": baseline["episode_id"],
                "object_category": baseline["object_category"],
                "action_trace_exact": divergence is None,
                "first_action_divergence_index": divergence,
                "baseline": {
                    name: metric_value(baseline, name) for name in METRICS
                },
                "correct": {
                    name: metric_value(correct, name) for name in METRICS
                },
            }
        )

    summaries = {label: summarize(rows) for label, rows in arms.items()}
    deltas = {
        name: summaries["correct"][name] - summaries["baseline"][name]
        for name in METRICS
    }
    paired = {
        name: scene_bootstrap(pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    positive = bool(
        deltas["success_025m"] > 0.0
        or deltas["spl_025m"] > 0.0
        or (deltas["soft_spl"] > 0.0 and deltas["final_dtg_m"] < 0.0)
    )
    output = {
        "schema": "nav3r-objectnav-v183-identity-fresh66-analysis/v1",
        "status": "passed",
        "role": (
            "identity-fresh developmental online stability evidence; "
            "all HM3D val scenes were historically touched"
        ),
        "episode_count": expected,
        "scene_count": 14,
        "video_count": 132,
        "freshness_scope": "episode_identity_only_not_scene_pristine",
        "controls_deferred_until_correct_cloud_positive_small_gain": True,
        "safety_and_activation_audit": {
            **counters,
            "mean_abs_underlying_v182_quality_gate": mean(gate_values),
            "zplusm_update_acceptance_rate": (
                counters["zplusm_accepted_count"]
                / counters["zplusm_observation_count"]
                if counters["zplusm_observation_count"]
                else None
            ),
            "zplusm_depth_error_p90_max_m": max(depth_p90) if depth_p90 else None,
            "full_action_update_audit": {
                "accepted": full_update_accepted,
                "valid_attempts": full_update_attempts,
                "acceptance_rate": (
                    full_update_accepted / full_update_attempts
                    if full_update_attempts
                    else None
                ),
                "generic_chain_default_minimum": 0.9,
                "generic_chain_default_passed": bool(
                    full_update_attempts
                    and full_update_accepted / full_update_attempts >= 0.9
                ),
                "rejection_reasons": dict(full_update_rejection_reasons),
                "atomic_rejection_retains_previous_valid_point_cache": True,
            },
        },
        "trajectory_pairing": {
            "comparison_signature": "step,phase,primitive_action,collision",
            "condition_specific_reconstruction_runtime_metadata_excluded": True,
            "exact_action_trajectory_count": exact_action_trajectories,
            "diverged_action_trajectory_count": expected - exact_action_trajectories,
            "first_action_divergence_min": (
                min(first_action_divergences) if first_action_divergences else None
            ),
            "first_action_divergence_median": (
                float(np.median(first_action_divergences))
                if first_action_divergences
                else None
            ),
        },
        "baseline": summaries["baseline"],
        "correct": summaries["correct"],
        "correct_minus_baseline": deltas,
        "paired_scene_cluster_bootstrap_report_only": paired,
        "positive_small_gain_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
            "bootstrap_ci_is_reported_not_a_hard_gate": True,
        },
        "pairs": pairs,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
