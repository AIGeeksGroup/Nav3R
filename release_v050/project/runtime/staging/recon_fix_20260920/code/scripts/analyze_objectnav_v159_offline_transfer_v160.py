#!/usr/bin/env python3
"""Paired diagnosis for v159 offline-to-MTU3D transfer.

This is descriptive only: it reads frozen held-out-train records after all
three checkpoints are selected.  It never trains, selects a checkpoint, or
touches HM3D validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Mapping


SEEDS = (42, 123, 777)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        row = json.loads(line)
        condition = str(row["condition"])
        identity = str(row["identity"])
        bucket = result.setdefault(condition, {})
        if identity in bucket:
            raise ValueError(f"duplicate {condition}/{identity} at {path}:{number}")
        bucket[identity] = row
    return result


def paired_binary(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
    field: str,
) -> dict[str, Any]:
    if set(left) != set(right):
        raise ValueError("paired identity sets differ")
    both_correct = left_only = right_only = both_wrong = 0
    by_target: dict[str, list[tuple[int, int]]] = {"frontier": [], "object": []}
    for identity in sorted(left):
        lval = int(bool(left[identity][field]))
        rval = int(bool(right[identity][field]))
        if lval and rval:
            both_correct += 1
        elif lval:
            left_only += 1
        elif rval:
            right_only += 1
        else:
            both_wrong += 1
        baseline = left[identity]
        prediction = int(baseline["decision_prediction"])
        target = prediction if bool(baseline["decision_correct"]) else 1 - prediction
        by_target["object" if target == 1 else "frontier"].append((lval, rval))
    count = len(left)

    def summarize(values: list[tuple[int, int]]) -> dict[str, Any]:
        size = len(values)
        l_only = sum(l and not r for l, r in values)
        r_only = sum(r and not l for l, r in values)
        return {
            "count": size,
            "left_accuracy": sum(l for l, _ in values) / size,
            "right_accuracy": sum(r for _, r in values) / size,
            "left_only_correct": l_only,
            "right_only_correct": r_only,
            "left_minus_right_net": (l_only - r_only) / size,
        }

    return {
        "count": count,
        "left_accuracy": (both_correct + left_only) / count,
        "right_accuracy": (both_correct + right_only) / count,
        "both_correct": both_correct,
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "both_wrong": both_wrong,
        "left_minus_right_net": (left_only - right_only) / count,
        "by_teacher_target_kind": {
            name: summarize(values) for name, values in by_target.items()
        },
    }


def paired_loss(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if set(left) != set(right):
        raise ValueError("paired identity sets differ")
    differences = [
        float(left[identity]["loss"]) - float(right[identity]["loss"])
        for identity in sorted(left)
    ]
    return {
        "left_minus_right_mean_loss": mean(differences),
        "left_better_count": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "right_better_count": sum(value > 0 for value in differences),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seed_reports: dict[str, Any] = {}
    baseline_reference: dict[str, dict[str, Any]] | None = None
    for seed in SEEDS:
        v159_root = args.runtime / "ptv3" / (
            f"objectnav_v159_v140_query_bridge_seed{seed}_20260819"
        )
        v140_root = args.runtime / "ptv3" / (
            f"objectnav_v140_geometric_shell_accum8_seed{seed}_20260818"
        )
        report = load_json(v159_root / "training_report.json")
        source = load_json(v140_root / "training_report.json")
        records = load_records(v159_root / "final_causal_records.jsonl")
        required = {"baseline", "correct", "coordinate_shuffle", "ptv3_backbone_zero"}
        if not required <= set(records):
            raise ValueError(f"seed {seed} lacks required conditions")
        if baseline_reference is None:
            baseline_reference = records["baseline"]
        elif records["baseline"] != baseline_reference:
            raise ValueError("frozen MTU3D baseline records differ across seeds")
        v140_conditions = source["best_selection"]["conditions"]
        seed_reports[str(seed)] = {
            "v159_status": report["status"],
            "v159_best_step": int(report["best_step"]),
            "frozen_integrity_passed": bool(
                report["overall_gates"]["frozen_integrity_passed"]
            ),
            "ptv3_zero_exact_cached_baseline": bool(
                report["final_causal_evaluation"]["strict_bridge_gate"]
                ["ptv3_zero_exact_cached_baseline_every_record"]
            ),
            "v140_source": {
                "correct_top1_accuracy": v140_conditions["correct"]["top1_accuracy"],
                "coordinate_top1_accuracy": v140_conditions["coordinate_shuffle"]["top1_accuracy"],
                "correct_joint_accuracy": v140_conditions["correct"]["joint_accuracy"],
                "coordinate_joint_accuracy": v140_conditions["coordinate_shuffle"]["joint_accuracy"],
            },
            "baseline_vs_correct": {
                "ground": paired_binary(records["baseline"], records["correct"], "ground_correct"),
                "joint": paired_binary(records["baseline"], records["correct"], "joint_correct"),
                "loss": paired_loss(records["baseline"], records["correct"]),
            },
            "correct_vs_coordinate": {
                "ground": paired_binary(records["correct"], records["coordinate_shuffle"], "ground_correct"),
                "joint": paired_binary(records["correct"], records["coordinate_shuffle"], "joint_correct"),
                "loss": paired_loss(records["correct"], records["coordinate_shuffle"]),
            },
        }

    baseline_ground = [
        seed_reports[str(seed)]["baseline_vs_correct"]["ground"]["left_accuracy"]
        for seed in SEEDS
    ]
    correct_ground = [
        seed_reports[str(seed)]["baseline_vs_correct"]["ground"]["right_accuracy"]
        for seed in SEEDS
    ]
    coordinate_ground = [
        seed_reports[str(seed)]["correct_vs_coordinate"]["ground"]["right_accuracy"]
        for seed in SEEDS
    ]
    v140_correct = [
        seed_reports[str(seed)]["v140_source"]["correct_top1_accuracy"]
        for seed in SEEDS
    ]
    v140_coordinate = [
        seed_reports[str(seed)]["v140_source"]["coordinate_top1_accuracy"]
        for seed in SEEDS
    ]
    result = {
        "schema": "nav3r-objectnav-v159-offline-transfer-diagnostic/v160",
        "status": "complete",
        "data_role": "official_hm3d_scene_disjoint_heldout_train_only",
        "formal_hm3d_validation_touched": False,
        "seeds": seed_reports,
        "three_seed_mean": {
            "frozen_mtu3d_baseline_ground_accuracy": mean(baseline_ground),
            "v159_correct_ground_accuracy": mean(correct_ground),
            "v159_coordinate_ground_accuracy": mean(coordinate_ground),
            "v159_correct_minus_baseline_ground": mean(correct_ground) - mean(baseline_ground),
            "v159_correct_minus_coordinate_ground": mean(correct_ground) - mean(coordinate_ground),
            "v140_correct_top1_accuracy": mean(v140_correct),
            "v140_coordinate_top1_accuracy": mean(v140_coordinate),
            "v140_correct_minus_coordinate_top1": mean(v140_correct) - mean(v140_coordinate),
            "v140_correct_minus_frozen_mtu3d_baseline_ground": mean(v140_correct) - mean(baseline_ground),
        },
        "interpretation_boundary": (
            "v140 establishes geometry-specific ranking relative to its matched "
            "coordinate control; it does not by itself establish that its standalone "
            "top1 is stronger than the frozen MTU3D baseline. v159 tests whether a "
            "loss-trained query residual transfers that signal without harming the "
            "baseline argmax."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output)}))


if __name__ == "__main__":
    main()
