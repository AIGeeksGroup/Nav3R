#!/usr/bin/env python3
"""Aggregate the preregistered train-only v178 early-quality panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SCHEMA = "nav3r-objectnav-v178-early-quality-three-seed-aggregate/v1"
REPORT_SCHEMA = "nav3r-mtu3d-ptv3-early-quality-gate-training/v178"
SEEDS = (42, 123, 777)


def aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if len(reports) != 3 or {int(row["seed"]) for row in reports} != set(SEEDS):
        raise ValueError("v178 aggregation requires exactly seeds 42/123/777")
    source_shas = {
        str(row.get("v178_bounded_source_adapter_sha256")) for row in reports
    }
    task_shas = {
        str(row.get("shared_task_adapter_checkpoint_sha256")) for row in reports
    }
    label_shas = {str(row.get("teacher_label_sha256")) for row in reports}
    seed_results: dict[str, Any] = {}
    for report in sorted(reports, key=lambda row: int(row["seed"])):
        if report.get("schema") != REPORT_SCHEMA:
            raise ValueError("v178 report schema drifted")
        causal = report.get("final_causal_evaluation") or {}
        conditions = causal.get("conditions") or {}
        if set(conditions) != {"baseline", "correct", "ptv3_backbone_zero"}:
            raise ValueError("v178 first efficacy panel must defer destructive controls")
        baseline = conditions["baseline"]
        correct = conditions["correct"]
        zero = conditions["ptv3_backbone_zero"]
        baseline_accuracy = float(baseline["online_action_accuracy"])
        correct_accuracy = float(correct["online_action_accuracy"])
        gain = correct_accuracy - baseline_accuracy
        rescue = int(correct.get("online_action_rescue_count", 0))
        harm = int(correct.get("online_action_harm_count", 0))
        seed_results[str(int(report["seed"]))] = {
            "status": report.get("status"),
            "adapter_sha256": report.get("adapter_checkpoint_sha256"),
            "best_step": int(report["best_step"]),
            "record_count": int(causal.get("record_count", 0)),
            "baseline_online_action_accuracy": baseline_accuracy,
            "correct_online_action_accuracy": correct_accuracy,
            "online_action_gain": gain,
            "online_action_rescue_count": rescue,
            "online_action_harm_count": harm,
            "net_rescue_minus_harm": rescue - harm,
            "correct_decision_exact_baseline": correct.get(
                "decision_logits_exact_baseline_every_record"
            ) is True,
            "ptv3_zero_exact_baseline": (
                zero.get("ground_logits_exact_baseline_every_record") is True
                and zero.get("decision_logits_exact_baseline_every_record") is True
            ),
            "frozen_integrity": all(
                value is True for value in (report.get("frozen_integrity") or {}).values()
            ),
            "bounded_onpolicy_label_acceptance": (
                (report.get("v178_onpolicy_label_acceptance") or {}).get("passed")
                is True
            ),
            "dynamic_early_quality_audit": (
                (report.get("v178_dynamic_early_quality_audit") or {}).get("passed")
                is True
            ),
            "formal_hm3d_validation_touched": report.get(
                "formal_hm3d_validation_touched"
            ),
        }
    gains = [seed_results[str(seed)]["online_action_gain"] for seed in SEEDS]
    net_rescues = [
        seed_results[str(seed)]["net_rescue_minus_harm"] for seed in SEEDS
    ]
    checks = {
        "all_reports_passed": all(row.get("status") == "pass" for row in reports),
        # Small gains are expected.  This is intentionally an inexpensive
        # direction gate before real closed-loop ObjectNav, not a publication
        # significance threshold.
        "mean_online_action_gain_strictly_positive": sum(gains) / 3.0 > 0.0,
        "at_least_one_seed_positive": any(value > 0.0 for value in gains),
        "at_least_two_of_three_seeds_nonnegative": sum(
            value >= 0.0 for value in gains
        ) >= 2,
        "no_seed_below_baseline_by_more_than_half_pp": min(gains) >= -0.005,
        "aggregate_rescue_exceeds_harm": sum(net_rescues) > 0,
        "correct_decision_exact_baseline_all_seeds": all(
            row["correct_decision_exact_baseline"] for row in seed_results.values()
        ),
        "ptv3_zero_exact_baseline_all_seeds": all(
            row["ptv3_zero_exact_baseline"] for row in seed_results.values()
        ),
        "frozen_integrity_all_seeds": all(
            row["frozen_integrity"] for row in seed_results.values()
        ),
        "bounded_onpolicy_labels_all_seeds": all(
            row["bounded_onpolicy_label_acceptance"]
            for row in seed_results.values()
        ),
        "dynamic_early_quality_audit_all_seeds": all(
            row["dynamic_early_quality_audit"] for row in seed_results.values()
        ),
        "same_bounded_source_all_seeds": len(source_shas) == 1
        and not (source_shas & {"None", ""}),
        "same_shared_task_baseline_all_seeds": len(task_shas) == 1
        and not (task_shas & {"None", ""}),
        "same_online_label_file_all_seeds": len(label_shas) == 1
        and not (label_shas & {"None", ""}),
        "formal_hm3d_validation_untouched_all_seeds": all(
            row["formal_hm3d_validation_touched"] is False
            for row in seed_results.values()
        ),
    }
    selected_seed = min(
        SEEDS,
        key=lambda seed: (
            -seed_results[str(seed)]["online_action_gain"],
            seed_results[str(seed)]["online_action_harm_count"],
            seed,
        ),
    )
    return {
        "schema": SCHEMA,
        "passed": all(checks.values()),
        "checks": checks,
        "mean_online_action_gain": sum(gains) / 3.0,
        "aggregate_net_rescue_minus_harm": sum(net_rescues),
        "seed_results": seed_results,
        "bounded_source_adapter_sha256": next(iter(source_shas)),
        "shared_task_adapter_sha256": next(iter(task_shas)),
        "teacher_label_sha256": next(iter(label_shas)),
        "predeclared_online_seed_selection": {
            "rule": (
                "largest_scene_disjoint_onpolicy_online_action_gain_then_lower_harm"
            ),
            "formal_hm3d_validation_used": False,
            "selected_seed": selected_seed,
            "selected_adapter_sha256": seed_results[str(selected_seed)][
                "adapter_sha256"
            ],
        },
        "controls_deferred_until_positive_online_direction": [
            "coordinate_shuffle",
            "wrong_scene",
        ],
        "claim_scope": (
            "official_hm3d_train_scene_disjoint_bounded-onpolicy direction gate; "
            "real closed-loop ObjectNav evidence pending"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    result = aggregate(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 3)


if __name__ == "__main__":
    main()
