#!/usr/bin/env python3
"""Aggregate the pre-registered v171 baseline/correct/PTv3-zero fast gate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SEEDS = (42, 123, 777)
CONDITIONS = ("baseline", "correct", "ptv3_backbone_zero")
BOOTSTRAP_SEED = 2026082102


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def scene_bootstrap(values: dict[str, list[float]]) -> dict[str, float]:
    scenes = sorted(values)
    scene_values = np.asarray(
        [float(np.mean(values[scene])) for scene in scenes], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.asarray(
        [
            float(np.mean(scene_values[rng.integers(0, len(scenes), len(scenes))]))
            for _ in range(5000)
        ],
        dtype=np.float64,
    )
    return {
        "scene_count": len(scenes),
        "estimate": float(scene_values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def frozen_base_ok(report: dict) -> bool:
    frozen = report.get("frozen_integrity") or {}
    required = (
        "mtu3d_state_unchanged",
        "point_ranker_state_unchanged_or_absent",
        "shared_point_free_task_adapter_state_unchanged",
        "v80_frozen_v77_base_state_unchanged_or_absent",
        "v100_frozen_v99_scorer_state_unchanged_or_absent",
        "optimizer_steps_positive",
        "nonzero_bridge_gradient_steps_positive",
    )
    return all(frozen.get(name) is True for name in required)


def main() -> None:
    args = parse_args()
    if len(args.report) != 3:
        raise ValueError("v171 fast aggregate requires exactly three reports")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    if sorted(int(report["seed"]) for report in reports) != list(SEEDS):
        raise ValueError("v171 reports must be seed42/123/777 exactly once")

    seed_results = {}
    scene_deltas: dict[str, list[float]] = defaultdict(list)
    for path, report in zip(args.report, reports):
        if report.get("fusion_mode") != "objectnav_v171":
            raise ValueError(f"not a v171 report: {path}")
        causal = report["final_causal_evaluation"]
        if tuple(causal.get("conditions_evaluated", ())) != CONDITIONS:
            raise ValueError(f"unexpected v171 conditions: {path}")
        summaries = causal["conditions"]
        baseline = summaries["baseline"]
        correct = summaries["correct"]
        seed = int(report["seed"])
        records_path = path.parent / "final_causal_records.jsonl"
        records = defaultdict(dict)
        for line in records_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            records[row["condition"]][row["identity"]] = row
        if set(records) != set(CONDITIONS):
            raise ValueError(f"record conditions drifted: {records_path}")
        if any(
            set(records[name]) != set(records["baseline"])
            for name in CONDITIONS[1:]
        ):
            raise ValueError(f"paired identities drifted: {records_path}")
        zero_ground_exact = all(
            row.get("ground_logits_exact_baseline") is True
            for row in records["ptv3_backbone_zero"].values()
        )
        zero_decision_exact = all(
            row.get("decision_logits_exact_baseline") is True
            for row in records["ptv3_backbone_zero"].values()
        )
        correct_decision_exact = all(
            row.get("decision_logits_exact_baseline") is True
            for row in records["correct"].values()
        )
        seed_results[str(seed)] = {
            "best_step": int(report["best_step"]),
            "baseline_online_action_accuracy": baseline["online_action_accuracy"],
            "correct_online_action_accuracy": correct["online_action_accuracy"],
            "online_action_gain": (
                correct["online_action_accuracy"]
                - baseline["online_action_accuracy"]
            ),
            "ground_gain": correct["ground_accuracy"] - baseline["ground_accuracy"],
            "joint_gain": correct["joint_accuracy"] - baseline["joint_accuracy"],
            "executable_ground_gain": (
                correct["executable_ground_accuracy"]
                - baseline["executable_ground_accuracy"]
            ),
            "online_action_rescue": correct["online_action_rescue_count"],
            "online_action_harm": correct["online_action_harm_count"],
            "correct_decision_exact_baseline": correct_decision_exact,
            "ptv3_zero_ground_exact": zero_ground_exact,
            "ptv3_zero_decision_exact": zero_decision_exact,
            "frozen_base_and_optimization_ok": frozen_base_ok(report),
            "trainable_state_changed": (report.get("frozen_integrity") or {}).get(
                "trainable_bridge_state_changed"
            ),
            "dynamic_early_token_audit": report[
                "v171_dynamic_early_token_audit"
            ],
        }
        for identity, correct_row in records["correct"].items():
            baseline_row = records["baseline"][identity]
            if correct_row["scene"] != baseline_row["scene"]:
                raise ValueError(f"paired scenes drifted: {identity}")
            scene_deltas[correct_row["scene"]].append(
                float(correct_row["online_action_correct"])
                - float(baseline_row["online_action_correct"])
            )

    gains = [seed_results[str(seed)]["online_action_gain"] for seed in SEEDS]
    checks = {
        # Moderate efficiency gate: a small repeatable gain is enough to earn
        # a real ObjectNav test; confidence intervals and perturbation controls
        # are reported later rather than used to suppress this first transfer.
        "mean_online_action_gain_positive": float(np.mean(gains)) > 0.0,
        "at_least_one_seed_positive": sum(gain > 0.0 for gain in gains) >= 1,
        "at_least_two_of_three_seeds_nonnegative": (
            sum(gain >= 0.0 for gain in gains) >= 2
        ),
        "no_seed_below_baseline_by_more_than_half_pp": min(gains) >= -0.005,
        "correct_decision_exact_baseline_all_seeds": all(
            seed_results[str(seed)]["correct_decision_exact_baseline"] is True
            for seed in SEEDS
        ),
        "ptv3_zero_exact_baseline_all_seeds": all(
            seed_results[str(seed)]["ptv3_zero_ground_exact"] is True
            and seed_results[str(seed)]["ptv3_zero_decision_exact"] is True
            for seed in SEEDS
        ),
        "frozen_base_and_optimization_valid_all_seeds": all(
            seed_results[str(seed)]["frozen_base_and_optimization_ok"] is True
            for seed in SEEDS
        ),
        "dynamic_early_token_audit_all_seeds": all(
            seed_results[str(seed)]["dynamic_early_token_audit"].get("passed")
            is True
            for seed in SEEDS
        ),
    }
    best_seed = max(SEEDS, key=lambda seed: seed_results[str(seed)]["online_action_gain"])
    output = {
        "schema": "nav3r-objectnav-v171-fast-three-seed-aggregate/v1",
        "interpretation": (
            "moderate efficiency gate for baseline/correct ObjectNav transfer; "
            "coordinate and wrong-scene controls are intentionally deferred"
        ),
        "seed_results": seed_results,
        "mean_online_action_gain": float(np.mean(gains)),
        "positive_seed_count": int(sum(gain > 0.0 for gain in gains)),
        "nonnegative_seed_count": int(sum(gain >= 0.0 for gain in gains)),
        "predeclared_online_seed_selection": {
            "rule": "largest_official_heldout_train_online_action_gain",
            "selected_seed": int(best_seed),
            "formal_hm3d_validation_used": False,
        },
        "scene_cluster_bootstrap_report_only": scene_bootstrap(scene_deltas),
        "checks": checks,
        "passed": all(checks.values()),
        "confidence_interval_not_an_early_hard_gate": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    raise SystemExit(0 if output["passed"] else 3)


if __name__ == "__main__":
    main()
