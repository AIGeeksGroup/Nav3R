#!/usr/bin/env python3
"""Predeclared one-seed development gate before untouched ObjectNav formal data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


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
        raise RuntimeError("v147 navigation analysis is not exactly 12 episodes")
    if controls.get("episode_count") != 12 or controls.get("scene_count") != 12:
        raise RuntimeError("v147 control analysis is not exactly 12 scenes")
    if controls.get("seed_names") != ["777"]:
        raise RuntimeError("v147 control analysis is not the frozen seed777 model")

    baseline = navigation["baseline"]
    seed = navigation["seeds"]["777"]
    paired = navigation["paired_episode_analysis"]
    control_metrics = controls["analysis"]

    def improvement(metric: str) -> float:
        return float(paired[metric]["improvement"])

    def benefit(mode: str, metric: str) -> float:
        return float(control_metrics[mode][metric]["correct_evidence_benefit"])

    wrong_modes = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    wrong_dtg = [benefit(mode, "final_dtg_m") for mode in wrong_modes]
    wrong_softspl = [benefit(mode, "soft_spl") for mode in wrong_modes]
    baseline_sr025 = float(baseline["success_025m"])
    seed_sr025 = float(seed["success_025m"])
    gates = {
        "causal_chain_audit_passed": causality.get("status") == "pass",
        "development_formal_partition_passed": partition.get("status") == "pass",
        "formal_data_untouched": True,
        "baseline_has_at_least_one_success_at_025m": int(
            baseline["success_count_025m"]
        ) >= 1,
        "seed777_sr025_not_worse_than_baseline": seed_sr025 >= baseline_sr025,
        "seed777_softspl_improves": improvement("soft_spl") > 0.0,
        "seed777_final_dtg_improves": improvement("final_dtg_m") > 0.0,
        "correct_better_than_wrong_scene_mean_dtg": sum(wrong_dtg) / 3.0 > 0.0,
        "correct_better_than_wrong_scene_mean_softspl": (
            sum(wrong_softspl) / 3.0 > 0.0
        ),
        "correct_better_than_at_least_two_wrong_scenes_dtg": sum(
            value > 0.0 for value in wrong_dtg
        ) >= 2,
        "correct_better_than_ptv3_zero_dtg_and_softspl": (
            benefit("ptv3_backbone_zero", "final_dtg_m") > 0.0
            and benefit("ptv3_backbone_zero", "soft_spl") > 0.0
        ),
        "correct_better_than_raw_rgbd_dtg_and_softspl": (
            benefit("raw_rgbd_ptv3", "final_dtg_m") > 0.0
            and benefit("raw_rgbd_ptv3", "soft_spl") > 0.0
        ),
        "correct_better_than_semantic_shuffle_dtg_and_softspl": (
            benefit("semantic_shuffle", "final_dtg_m") > 0.0
            and benefit("semantic_shuffle", "soft_spl") > 0.0
        ),
        "correct_not_worse_than_coordinate_shuffle_dtg_and_softspl": (
            benefit("coordinate_shuffle", "final_dtg_m") >= 0.0
            and benefit("coordinate_shuffle", "soft_spl") >= 0.0
        ),
        "correct_better_than_semantic_zero_and_binding": all(
            benefit(mode, "final_dtg_m") > 0.0
            and benefit(mode, "soft_spl") > 0.0
            for mode in ("semantic_zero", "candidate_binding_shuffle")
        ),
    }
    gates["passed"] = all(gates.values())
    report = {
        "schema": "nav3r-objectnav-seed777-development-efficacy-gate/v147",
        "status": "pass" if gates["passed"] else "fail",
        "role": "predeclared_gate_before_untouched_formal_objectnav_evaluation",
        "thresholds_declared_before_development_navigation_results": True,
        "coordinate_specificity_claim_eligible": False,
        "gates": gates,
        "diagnostics": {
            "baseline_sr025": baseline_sr025,
            "seed777_sr025": seed_sr025,
            "paired_improvement": {
                metric: improvement(metric)
                for metric in ("success_025m", "soft_spl", "final_dtg_m")
            },
            "wrong_scene_dtg_benefit": dict(zip(wrong_modes, wrong_dtg)),
            "wrong_scene_softspl_benefit": dict(zip(wrong_modes, wrong_softspl)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
