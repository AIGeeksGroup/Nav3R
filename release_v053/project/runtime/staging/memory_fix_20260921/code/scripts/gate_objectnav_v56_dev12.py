#!/usr/bin/env python3
"""Predeclared efficacy gate before touching the final ObjectNav panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--navigation-analysis", type=Path, required=True)
    parser.add_argument("--control-analysis", type=Path, required=True)
    parser.add_argument("--causality-audit", type=Path, required=True)
    parser.add_argument("--partition-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    navigation = json.loads(args.navigation_analysis.read_text(encoding="utf-8"))
    controls = json.loads(args.control_analysis.read_text(encoding="utf-8"))
    causality = json.loads(args.causality_audit.read_text(encoding="utf-8"))
    partition = json.loads(args.partition_audit.read_text(encoding="utf-8"))
    if navigation["selection"]["episode_count"] != 12:
        raise RuntimeError("development navigation analysis is not 12 episodes")
    if controls.get("episode_count") != 12 or controls.get("scene_count") != 12:
        raise RuntimeError("development control analysis is not 12 scenes")

    paired = navigation["paired_episode_analysis"]
    baseline = navigation["baseline"]
    seeds = navigation["seeds"]
    control_metrics = controls["analysis"]

    def benefit(mode: str, metric: str) -> float:
        return float(control_metrics[mode][metric]["correct_evidence_benefit"])

    def ci_low(mode: str, metric: str) -> float:
        return float(
            control_metrics[mode][metric][
                "scene_cluster_bootstrap_benefit_95_percent_ci"
            ][0]
        )

    wrong_modes = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    seed_successes = [float(value["success_025m"]) for value in seeds.values()]
    baseline_success = float(baseline["success_025m"])
    stable_seed_count = sum(value >= baseline_success for value in seed_successes)
    positive_seed_count = sum(value > baseline_success for value in seed_successes)

    gates: dict[str, bool] = {
        "causal_chain_audit_passed": causality.get("status") == "pass",
        "development_final_scene_and_identity_disjoint": (
            partition.get("status") == "pass"
            and partition.get("scene_overlap_count") == 0
            and partition.get("episode_identity_overlap_count") == 0
        ),
        "baseline_has_at_least_one_success_at_025m": int(
            baseline["success_count_025m"]
        ) >= 1,
        "three_seed_sr025_gain_at_least_5pp": float(
            paired["success_025m"]["improvement"]
        ) >= 0.05,
        "three_seed_softspl_improves": float(paired["soft_spl"]["improvement"]) > 0.0,
        "three_seed_final_dtg_improves": float(paired["final_dtg_m"]["improvement"]) > 0.0,
        "softspl_or_final_dtg_scene_bootstrap_ci_low_above_zero": (
            float(
                paired["soft_spl"][
                    "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci"
                ][0]
            )
            > 0.0
            or float(
                paired["final_dtg_m"][
                    "scene_cluster_bootstrap_scene_macro_improvement_95_percent_ci"
                ][0]
            )
            > 0.0
        ),
        "at_least_two_seeds_nonworse_sr025": stable_seed_count >= 2,
        "at_least_two_seeds_strictly_better_sr025": positive_seed_count >= 2,
        "correct_final_dtg_better_than_each_wrong_scene": all(
            benefit(mode, "final_dtg_m") > 0.0 for mode in wrong_modes
        ),
        "correct_softspl_better_than_each_wrong_scene": all(
            benefit(mode, "soft_spl") > 0.0 for mode in wrong_modes
        ),
        "at_least_two_wrong_scene_final_dtg_ci_lows_above_zero": sum(
            ci_low(mode, "final_dtg_m") > 0.0 for mode in wrong_modes
        )
        >= 2,
        "correct_better_than_ptv3_zero": (
            benefit("ptv3_backbone_zero", "final_dtg_m") > 0.0
            and benefit("ptv3_backbone_zero", "soft_spl") > 0.0
        ),
        "correct_better_than_raw_rgbd_ptv3": (
            benefit("raw_rgbd_ptv3", "final_dtg_m") > 0.0
            and benefit("raw_rgbd_ptv3", "soft_spl") > 0.0
        ),
        "correct_better_than_coordinate_and_semantic_shuffle": all(
            benefit(mode, "final_dtg_m") > 0.0
            for mode in ("coordinate_shuffle", "semantic_shuffle")
        ),
        "correct_better_than_semantic_zero_and_candidate_binding": all(
            benefit(mode, "final_dtg_m") > 0.0
            and benefit(mode, "soft_spl") > 0.0
            for mode in ("semantic_zero", "candidate_binding_shuffle")
        ),
    }
    gates["passed"] = all(gates.values())
    report: dict[str, Any] = {
        "schema": "nav3r-objectnav-v56-development-efficacy-gate/v1",
        "status": "pass" if gates["passed"] else "fail",
        "role": "predeclared_gate_before_untouched_formal_objectnav_evaluation",
        "thresholds_declared_before_development_results": True,
        "gates": gates,
        "diagnostics": {
            "baseline_sr025": baseline_success,
            "seed_sr025": seed_successes,
            "stable_seed_count": stable_seed_count,
            "positive_seed_count": positive_seed_count,
            "paired_sr025_improvement": paired["success_025m"]["improvement"],
            "paired_softspl_improvement": paired["soft_spl"]["improvement"],
            "paired_final_dtg_improvement": paired["final_dtg_m"]["improvement"],
            "wrong_scene_final_dtg_benefit": {
                mode: benefit(mode, "final_dtg_m") for mode in wrong_modes
            },
            "wrong_scene_softspl_benefit": {
                mode: benefit(mode, "soft_spl") for mode in wrong_modes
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
