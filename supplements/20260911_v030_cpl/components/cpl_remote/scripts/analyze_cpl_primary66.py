#!/usr/bin/env python3
"""Analyze the preregistered all-scene primary causal controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import analyze_cpl66 as full


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-cpl-val36-balanced66"
        and selection.get("episode_count") == full.EXPECTED
        and selection.get("unique_scene_count") == 36
        and prereg.get("created_before_smoke_and_formal_outcomes") is True
    ):
        raise RuntimeError("primary66 selection/preregistration drift")

    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    baseline = full.index_rows(args.main_root / "baseline", expected, "baseline")
    correct = full.index_rows(args.main_root / "correct", expected, "correct")
    coordinate = full.index_rows(args.main_root / "coordinate", expected, "coordinate")
    ptv3_zero = full.index_rows(args.control_root / "ptv3_zero", expected, "ptv3_zero")
    wrong_scene_1 = full.index_rows(args.control_root / "wrong_scene_1", expected, "wrong_scene_1")
    arms = {
        "correct": correct,
        "coordinate": coordinate,
        "ptv3_zero": ptv3_zero,
        "wrong_scene_1": wrong_scene_1,
    }
    summaries = {label: full.summarize(rows) for label, rows in arms.items()}
    comparisons = {}
    for control_index, label in enumerate(("coordinate", "ptv3_zero", "wrong_scene_1")):
        rows = arms[label]
        comparisons[f"correct_vs_{label}"] = {
            "benefit_point_estimate": full.benefit_delta(summaries["correct"], summaries[label]),
            "scene_cluster_bootstrap_ci95": {
                metric: full.scene_bootstrap(
                    correct, rows, metric,
                    seed=2026090300 + 100 * control_index + metric_index,
                )
                for metric_index, metric in enumerate(full.METRICS)
            },
            "episode_direction": {
                metric: full.paired_direction(correct, rows, metric)
                for metric in full.METRICS
            },
        }

    correct_audit = full.audit_common_decisions(correct)
    coordinate_audit = full.audit_coordinate(coordinate)
    ptv3_zero_audit = full.audit_control("ptv3_zero", ptv3_zero, baseline)
    wrong_scene_audit = full.audit_control("wrong_scene_1", wrong_scene_1, baseline)
    integrity = {
        "correct_chain_contract_passed": correct_audit["passed"],
        "coordinate_chain_contract_passed": coordinate_audit["passed"],
        "ptv3_zero_exact_frozen_baseline": ptv3_zero_audit["passed"],
        "wrong_scene_contract_passed": wrong_scene_audit["passed"],
    }
    effects = {
        f"correct_above_{label}_on_sr025_and_spl025": all(
            comparisons[f"correct_vs_{label}"]["benefit_point_estimate"][metric] > 0.0
            for metric in ("success_025m", "spl_025m")
        )
        for label in ("coordinate", "ptv3_zero", "wrong_scene_1")
    }
    output = {
        "schema": "nav3r-objectnav-cpl-primary-mechanism66-analysis/v1",
        "status": "passed" if all(integrity.values()) else "failed",
        "episode_count_per_condition": full.EXPECTED,
        "scene_count": 36,
        "summaries": summaries,
        "comparisons": comparisons,
        "correct_audit": correct_audit,
        "coordinate_audit": coordinate_audit,
        "ptv3_zero_audit": ptv3_zero_audit,
        "wrong_scene_1_audit": wrong_scene_audit,
        "integrity_gates": integrity,
        "effect_checks_report_only": effects,
        "interpretation": {
            "confidence_intervals_are_report_only": True,
            "no_threshold_selected_from_control_outcomes": True,
            "wrong_scene_replica_2_and_3_pending": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "integrity": integrity, "effects": effects}, ensure_ascii=False))


if __name__ == "__main__":
    main()
