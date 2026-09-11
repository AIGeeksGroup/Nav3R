#!/usr/bin/env python3
"""Analyze the preregistered val36 v187_cpl/v189_cpl causal panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


EXPECTED = 66
METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)
CONTROL_MODES = {
    "raw_rgbd": "raw_rgbd_ptv3",
    "ptv3_zero": "ptv3_backbone_zero",
    "semantic_zero": "semantic_zero",
    "semantic_shuffle": "semantic_shuffle",
    "wrong_scene_1": "wrong_scene_1",
    "wrong_scene_2": "wrong_scene_2",
    "wrong_scene_3": "wrong_scene_3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def index_rows(
    path: Path, expected: set[str], label: str
) -> dict[str, dict[str, Any]]:
    rows = read_rows(path)
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row.get("identity_sha256", ""))
        if identity not in expected:
            raise RuntimeError(f"{label}: unexpected identity {identity}")
        if identity in indexed:
            raise RuntimeError(f"{label}: duplicate identity {identity}")
        if row.get("status") != "complete":
            raise RuntimeError(f"{label}: incomplete episode {identity}")
        video = Path(str(row.get("video", "")))
        if not video.is_file() or video.stat().st_size <= 1000:
            raise RuntimeError(f"{label}: missing/truncated video {video}")
        indexed[identity] = row
    if set(indexed) != expected:
        raise RuntimeError(
            f"{label}: identity drift missing={len(expected-set(indexed))} "
            f"extra={len(set(indexed)-expected)}"
        )
    return indexed


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {
        metric: mean(float(row[metric]) for row in rows.values())
        for metric in METRICS
    }


def benefit_delta(
    correct: dict[str, float], control: dict[str, float]
) -> dict[str, float]:
    return {
        metric: (
            float(control[metric]) - float(correct[metric])
            if metric in {"final_dtg_m", "collision_per_action_rate"}
            else float(correct[metric]) - float(control[metric])
        )
        for metric in METRICS
    }


def scene_bootstrap(
    correct: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    metric: str,
    *,
    seed: int,
    samples: int = 100_000,
) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for identity, row in correct.items():
        delta = float(row[metric]) - float(control[identity][metric])
        if metric in {"final_dtg_m", "collision_per_action_rate"}:
            delta = -delta
        grouped[str(row["scene_id"])].append(delta)
    scene_values = np.asarray(
        [mean(values) for _, values in sorted(grouped.items())], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    choices = rng.integers(0, len(scene_values), size=(samples, len(scene_values)))
    return [
        float(value)
        for value in np.quantile(scene_values[choices].mean(axis=1), [0.025, 0.975])
    ]


def paired_direction(
    correct: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    metric: str,
) -> dict[str, int]:
    positive = negative = ties = 0
    for identity, row in correct.items():
        delta = float(row[metric]) - float(control[identity][metric])
        if metric in {"final_dtg_m", "collision_per_action_rate"}:
            delta = -delta
        if delta > 1.0e-12:
            positive += 1
        elif delta < -1.0e-12:
            negative += 1
        else:
            ties += 1
    return {"positive": positive, "ties": ties, "negative": negative}


def primitive_actions(row: dict[str, Any]) -> list[str]:
    """Return a schema-stable primitive-action trace for exact comparisons.

    Current ObjectNav rollout records store the canonical Habitat action name
    in ``action``.  Older cached records used an integer ``action_id``.  The
    causal audit only needs equality within a paired rollout schema, so retain
    either representation with an explicit prefix instead of assuming one
    field is universally present.
    """
    output: list[str] = []
    for item in row.get("action_trace") or []:
        if not isinstance(item, dict):
            raise TypeError("action_trace entries must be mappings")
        if "action" in item:
            output.append(f"name:{str(item['action']).strip().upper()}")
        elif "action_id" in item:
            output.append(f"id:{int(item['action_id'])}")
        else:
            raise KeyError("action_trace entry has neither action nor action_id")
    return output


def audit_common_decisions(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total = active = abstained = decision_exact = target_independent = 0
    for row in rows.values():
        if row.get("zplusm_navigation_update_schedule") != "defer_commit_until_translation":
            raise RuntimeError("control arm scheduler drifted")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            safety = details.get("v183_active_class_safe_audit") or {}
            total += 1
            if details.get("nav3r_point_branch_active") is True:
                active += 1
                decision_exact += int(
                    safety.get("decision_logits_exact_frozen_baseline") is True
                )
                target_independent += int(
                    safety.get("goal_coordinates_used") is False
                    and safety.get("teacher_labels_used") is False
                    and safety.get("navigation_outcomes_used") is False
                )
            else:
                abstained += 1
                decision_exact += int(
                    details.get("nav3r_no_point_baseline_abstention") is True
                    and details.get("nav3r_no_point_exact_baseline_code_path") is True
                )
                target_independent += int(
                    details.get("nav3r_no_point_goal_coordinates_used") is False
                    and details.get("nav3r_no_point_teacher_labels_used") is False
                    and details.get("nav3r_no_point_navigation_outcomes_used") is False
                )
    return {
        "decision_count": total,
        "point_active_decision_count": active,
        "no_point_baseline_abstention_count": abstained,
        "decision_logits_exact_frozen_baseline_count": decision_exact,
        "target_independent_count": target_independent,
        "passed": total > 0 and decision_exact == total and target_independent == total,
    }


def audit_control(
    label: str,
    rows: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    expected_mode = CONTROL_MODES[label]
    mode_ok = all(row.get("candidate_local_control_mode") == expected_mode for row in rows.values())
    common = audit_common_decisions(rows)
    output: dict[str, Any] = {
        "expected_mode": expected_mode,
        "mode_exact_every_episode": mode_ok,
        "common_decision_contract": common,
    }
    if label == "raw_rgbd":
        raw_mode_ok = all(
            row.get("point_source_mode") == "raw_habitat_rgbd_accumulation"
            for row in rows.values()
        )
        output.update(
            {
                "raw_habitat_rgbd_point_source_every_episode": raw_mode_ok,
                "passed": mode_ok and common["passed"] and raw_mode_ok,
            }
        )
    elif label == "ptv3_zero":
        exact_actions = sum(
            primitive_actions(row) == primitive_actions(baseline[identity])
            for identity, row in rows.items()
        )
        exact_metrics = sum(
            all(float(row[m]) == float(baseline[identity][m]) for m in METRICS)
            for identity, row in rows.items()
        )
        zero_total = zero_ground = zero_decision = 0
        for row in rows.values():
            for decision in row.get("decision_trace") or []:
                details = decision.get("details") or {}
                zero_total += 1
                zero_ground += int(float(details.get("nav3r_ground_max_abs_delta", -1.0)) == 0.0)
                zero_decision += int(float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0)
        output.update(
            {
                "primitive_action_exact_baseline_count": exact_actions,
                "metric_vector_exact_baseline_count": exact_metrics,
                "ground_logits_exact_baseline_count": zero_ground,
                "decision_logits_exact_baseline_count": zero_decision,
                "control_decision_count": zero_total,
                "passed": (
                    mode_ok
                    and common["passed"]
                    and exact_actions == EXPECTED
                    and exact_metrics == EXPECTED
                    and zero_total > 0
                    and zero_ground == zero_total
                    and zero_decision == zero_total
                ),
            }
        )
    elif label.startswith("wrong_scene_"):
        replica = int(label.rsplit("_", 1)[-1])
        total = strong = 0
        for row in rows.values():
            for decision in row.get("decision_trace") or []:
                audit = (decision.get("details") or {}).get("wrong_scene_control")
                if not audit:
                    continue
                total += 1
                strong += int(
                    audit.get("schema") == "nav3r-online-wrong-scene-control/v30"
                    and int(audit.get("replica", -1)) == replica
                    and audit.get("source_split") == "train"
                    and audit.get("same_scene") is False
                    and audit.get("selection_uses_navigation_outcomes") is False
                    and audit.get("goal_coordinates_loaded") is False
                    and audit.get("per_candidate_point_counts_exactly_matched") is True
                    and audit.get("per_candidate_semantic_counts_exactly_matched") is True
                )
        output.update(
            {
                "matched_wrong_scene_decision_count": total,
                "strong_wrong_scene_contract_count": strong,
                "passed": mode_ok and common["passed"] and total > 0 and strong == total,
            }
        )
    else:
        output["passed"] = mode_ok and common["passed"]
    return output


def audit_coordinate(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common = audit_common_decisions(rows)
    controls = [
        (decision.get("details") or {}).get("pre_ptv3_coordinate_control")
        for row in rows.values()
        for decision in (row.get("decision_trace") or [])
        if (decision.get("details") or {}).get("pre_ptv3_coordinate_control")
    ]
    strong = sum(
        item.get("schema") == "nav3r-pre-ptv3-coordinate-control/v156"
        and item.get("mode") == "pre_ptv3_axis_scramble"
        and float(item.get("coordinate_changed_fraction", 0.0)) >= 0.99
        and float(item.get("grid_coordinate_changed_fraction", 0.0)) >= 0.99
        and item.get("input_feature_tensor_exact") is True
        and item.get("batch_tensor_exact") is True
        and item.get("ptv3_reencoded_after_intervention") is True
        and item.get("goal_coordinates_used") is False
        and item.get("navigation_outcomes_used") is False
        for item in controls
    )
    return {
        "decision_count": len(controls),
        "strong_coordinate_intervention_count": strong,
        "common_decision_contract": common,
        "passed": bool(controls) and strong == len(controls) and common["passed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--coordinate-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-cpl-val36-balanced66"
        and selection.get("episode_count") == EXPECTED
        and selection.get("unique_scene_count") == 36
        and prereg.get("schema") == "nav3r-objectnav-v187-v189-v191-cpl-preregistration/v1"
        and prereg.get("created_before_smoke_and_formal_outcomes") is True
        and prereg.get("v187_cpl", {}).get("selection_internal_sha256")
        == selection.get("selection_sha256")
        and prereg.get("v189_cpl", {}).get("new_conditions") == list(CONTROL_MODES)
    ):
        raise RuntimeError("cpl66 selection/preregistration drift")
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    baseline = index_rows(args.main_root / "baseline", expected, "baseline")
    correct = index_rows(args.main_root / "correct", expected, "correct")
    coordinate = index_rows(args.coordinate_root / "coordinate", expected, "coordinate")
    controls = {
        label: index_rows(args.control_root / label, expected, label)
        for label in CONTROL_MODES
    }
    all_rows = {"baseline": baseline, "correct": correct, "coordinate": coordinate, **controls}
    summaries = {label: summarize(rows) for label, rows in all_rows.items()}
    comparisons: dict[str, Any] = {}
    for control_index, (label, rows) in enumerate(
        {"baseline": baseline, "coordinate": coordinate, **controls}.items()
    ):
        comparisons[f"correct_vs_{label}"] = {
            "benefit_point_estimate": benefit_delta(summaries["correct"], summaries[label]),
            "scene_cluster_bootstrap_ci95": {
                metric: scene_bootstrap(
                    correct,
                    rows,
                    metric,
                    seed=2026082400 + 100 * control_index + metric_index,
                )
                for metric_index, metric in enumerate(METRICS)
            },
            "episode_direction": {
                metric: paired_direction(correct, rows, metric) for metric in METRICS
            },
        }

    wrong_mean = {
        metric: mean(summaries[f"wrong_scene_{replica}"][metric] for replica in (1, 2, 3))
        for metric in METRICS
    }
    comparisons["correct_vs_wrong_scene_three_replica_mean"] = {
        "benefit_point_estimate": benefit_delta(summaries["correct"], wrong_mean)
    }
    control_audits = {
        label: audit_control(label, rows, baseline) for label, rows in controls.items()
    }
    coordinate_audit = audit_coordinate(coordinate)
    correct_audit = audit_common_decisions(correct)
    integrity_gates = {
        "correct_chain_contract_passed": correct_audit["passed"],
        "coordinate_chain_contract_passed": coordinate_audit["passed"],
        "all_control_chain_contracts_passed": all(
            audit["passed"] for audit in control_audits.values()
        ),
        "ptv3_zero_exact_frozen_baseline": control_audits["ptv3_zero"]["passed"],
    }
    effect_checks = {
        "correct_above_baseline_on_sr025_or_spl025": any(
            comparisons["correct_vs_baseline"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "correct_above_raw_rgbd_on_sr025_and_spl025": all(
            comparisons["correct_vs_raw_rgbd"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "correct_above_ptv3_zero_on_sr025_and_spl025": all(
            comparisons["correct_vs_ptv3_zero"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "correct_above_semantic_shuffle_on_sr025_and_spl025": all(
            comparisons["correct_vs_semantic_shuffle"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "correct_above_wrong_scene_mean_on_sr025_and_spl025": all(
            comparisons["correct_vs_wrong_scene_three_replica_mean"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
        "correct_above_coordinate_on_sr025_and_spl025": all(
            comparisons["correct_vs_coordinate"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        ),
    }
    output = {
        "schema": "nav3r-objectnav-v187-v189-cpl-val36-ablation66-analysis/v1",
        "status": "passed" if all(integrity_gates.values()) else "failed",
        "episode_count_per_condition": EXPECTED,
        "scene_count": len({str(row["scene_id"]) for row in selection["episodes"]}),
        "new_control_video_count": EXPECTED * len(CONTROL_MODES),
        "selection_file_sha256": sha256_file(args.selection),
        "preregistration_file_sha256": sha256_file(args.preregistration),
        "summaries": summaries,
        "comparisons": comparisons,
        "wrong_scene_three_replica_mean_summary": wrong_mean,
        "correct_audit": correct_audit,
        "coordinate_audit": coordinate_audit,
        "control_audits": control_audits,
        "integrity_gates": integrity_gates,
        "effect_checks_report_only": effect_checks,
        "interpretation": {
            "confidence_intervals_are_report_only": True,
            "no_control_threshold_was_selected_from_control_outcomes": True,
            "semantic_zero_is_diagnostic_not_a_required_gate": True,
            "efficacy_checks_do_not_stop_the_user_requested_full_execution": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "integrity_gates": integrity_gates, "effect_checks": effect_checks}, ensure_ascii=False))


if __name__ == "__main__":
    main()
