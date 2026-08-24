#!/usr/bin/env python3
"""Fail-closed gate for the untouched, scene-disjoint ObjectNav evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--control-analysis", type=Path, required=True)
    parser.add_argument("--causality-audit", type=Path, required=True)
    parser.add_argument("--development-gate", type=Path, required=True)
    parser.add_argument("--partition-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    controls = json.loads(args.control_analysis.read_text(encoding="utf-8"))
    causality = json.loads(args.causality_audit.read_text(encoding="utf-8"))
    development = json.loads(args.development_gate.read_text(encoding="utf-8"))
    partition = json.loads(args.partition_audit.read_text(encoding="utf-8"))
    selection = analysis["selection"]
    if selection["episode_count"] != 360:
        raise RuntimeError("formal ObjectNav analysis is not the locked 360 episodes")
    if selection["internal_selection_sha256"] != partition["formal_selection_sha256"]:
        raise RuntimeError("formal ObjectNav selection identity drift")
    paired = analysis["paired_episode_analysis"]
    baseline = analysis["baseline"]
    seeds = analysis["seeds"]
    baseline_sr025 = float(baseline["success_025m"])
    seed_sr025 = [float(row["success_025m"]) for row in seeds.values()]
    if (
        controls.get("status") != "pass"
        or controls.get("episode_count") != 360
        or controls.get("seed_names") != ["42"]
        or controls.get("all_baseline_correct_and_control_arms_share_frozen_stack")
        is not True
    ):
        raise RuntimeError("formal seed-42 point-control panel is incomplete")
    control_metrics = controls["analysis"]

    def improvement(metric: str) -> float:
        return float(paired[metric]["improvement"])

    def ci_low(metric: str) -> float:
        return float(
            paired[metric][
                "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci"
            ][0]
        )

    def control_benefit(mode: str, metric: str) -> float:
        return float(control_metrics[mode][metric]["correct_evidence_benefit"])

    def control_ci_low(mode: str, metric: str) -> float:
        return float(
            control_metrics[mode][metric][
                "scene_cluster_bootstrap_benefit_95_percent_ci"
            ][0]
        )

    wrong_modes = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")

    gates = {
        "development_gate_passed_before_formal": development.get("status") == "pass",
        "formal_online_causality_audit_passed": causality.get("status") == "pass",
        "formal_control_panel_uses_one_shared_frozen_stack": (
            controls.get("all_baseline_correct_and_control_arms_share_frozen_stack")
            is True
        ),
        "formal_scene_disjoint_from_development": (
            partition.get("status") == "pass"
            and partition.get("scene_overlap_count") == 0
            and partition.get("episode_identity_overlap_count") == 0
        ),
        "formal_exact_episodes_unseen_across_historical_rollouts": (
            partition.get("formal_historical_identity_overlap_count") == 0
            and partition.get(
                "formal_is_exact_episode_pristine_across_the_full_research_history"
            )
            is True
        ),
        "historical_public_val_scene_exposure_disclosed": (
            partition.get("all_public_val_scenes_historically_touched") is True
            and partition.get(
                "formal_is_scene_pristine_across_the_full_research_history"
            )
            is False
            and partition.get(
                "hidden_habitat_test_submission_required_for_scene_pristine_claim"
            )
            is True
        ),
        "baseline_not_all_zero_at_025m": int(baseline["success_count_025m"]) > 0,
        "sr025_gain_at_least_2pp": improvement("success_025m") >= 0.02,
        "spl025_improves": improvement("spl_025m") > 0.0,
        "sr010_gain_at_least_1pp": improvement("success_010m") >= 0.01,
        "spl010_improves": improvement("spl_010m") > 0.0,
        "softspl_scene_bootstrap_ci_low_above_zero": ci_low("soft_spl") > 0.0,
        "final_dtg_scene_bootstrap_ci_low_above_zero": ci_low("final_dtg_m") > 0.0,
        "sr025_scene_bootstrap_ci_low_above_zero": ci_low("success_025m") > 0.0,
        "at_least_two_seeds_strictly_better_sr025": sum(
            value > baseline_sr025 for value in seed_sr025
        )
        >= 2,
        "no_seed_worse_sr025_by_more_than_2pp": all(
            value >= baseline_sr025 - 0.02 for value in seed_sr025
        ),
        "seed42_correct_better_than_each_wrong_scene_dtg_and_softspl": all(
            control_benefit(mode, "final_dtg_m") > 0.0
            and control_benefit(mode, "soft_spl") > 0.0
            for mode in wrong_modes
        ),
        "at_least_two_wrong_scene_dtg_scene_ci_lows_above_zero": sum(
            control_ci_low(mode, "final_dtg_m") > 0.0 for mode in wrong_modes
        )
        >= 2,
        "seed42_correct_better_than_raw_rgbd_dtg_and_softspl": (
            control_benefit("raw_rgbd_ptv3", "final_dtg_m") > 0.0
            and control_benefit("raw_rgbd_ptv3", "soft_spl") > 0.0
        ),
        "raw_rgbd_comparison_has_positive_scene_ci_for_dtg_or_softspl": (
            control_ci_low("raw_rgbd_ptv3", "final_dtg_m") > 0.0
            or control_ci_low("raw_rgbd_ptv3", "soft_spl") > 0.0
        ),
        "seed42_correct_better_than_ptv3_zero_dtg_and_softspl": (
            control_benefit("ptv3_backbone_zero", "final_dtg_m") > 0.0
            and control_benefit("ptv3_backbone_zero", "soft_spl") > 0.0
        ),
        "seed42_correct_better_than_coordinate_semantic_and_binding_controls": all(
            control_benefit(mode, "final_dtg_m") > 0.0
            for mode in (
                "coordinate_shuffle",
                "semantic_shuffle",
                "semantic_zero",
                "candidate_binding_shuffle",
            )
        ),
    }
    gates["passed"] = all(gates.values())
    report = {
        "schema": "nav3r-objectnav-v64-fresh-episode-formal-efficacy-gate/v1",
        "status": "pass" if gates["passed"] else "fail",
        "thresholds_declared_before_formal_results": True,
        "formal_results_used_for_model_or_threshold_selection": False,
        "claim_scope": partition.get("claim_scope"),
        "scene_pristine_hidden_test_claim_made": False,
        "gates": gates,
        "diagnostics": {
            "baseline_sr025": baseline_sr025,
            "seed_sr025": seed_sr025,
            "improvement": {
                metric: improvement(metric)
                for metric in (
                    "success_010m", "spl_010m", "success_025m", "spl_025m",
                    "soft_spl", "final_dtg_m",
                )
            },
            "scene_bootstrap_ci_low": {
                metric: ci_low(metric)
                for metric in ("success_025m", "soft_spl", "final_dtg_m")
            },
            "seed42_control_benefits": {
                mode: {
                    metric: control_benefit(mode, metric)
                    for metric in ("soft_spl", "final_dtg_m")
                }
                for mode in control_metrics
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
