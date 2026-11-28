#!/usr/bin/env python3
"""Aggregate the pre-registered v170 fast baseline/correct/PTv3-zero panel."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


SEEDS = (42, 123, 777)
CONDITIONS = ("baseline", "correct", "ptv3_backbone_zero")
BOOTSTRAP_SEED = 2026082101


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


def main() -> None:
    args = parse_args()
    if len(args.report) != 3:
        raise ValueError("v170 fast aggregate requires exactly three reports")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    if sorted(int(report["seed"]) for report in reports) != list(SEEDS):
        raise ValueError("v170 reports must be seed42/123/777 exactly once")

    seed_results = {}
    scene_deltas: dict[str, list[float]] = defaultdict(list)
    for path, report in zip(args.report, reports):
        if report.get("fusion_mode") != "objectnav_v170":
            raise ValueError(f"not a v170 report: {path}")
        causal = report["final_causal_evaluation"]
        if tuple(causal.get("conditions_evaluated", ())) != CONDITIONS:
            raise ValueError(f"unexpected v170 conditions: {path}")
        summaries = causal["conditions"]
        baseline = summaries["baseline"]
        correct = summaries["correct"]
        zero = summaries["ptv3_backbone_zero"]
        seed = int(report["seed"])
        records_path = path.parent / "final_causal_records.jsonl"
        records = defaultdict(dict)
        for line in records_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            records[row["condition"]][row["identity"]] = row
        if set(records) != set(CONDITIONS):
            raise ValueError(f"record conditions drifted: {records_path}")
        if set(records["baseline"]) != set(records["correct"]):
            raise ValueError(f"paired identities drifted: {records_path}")
        zero_ground_exact = all(
            row.get("ground_logits_exact_baseline") is True
            for row in records["ptv3_backbone_zero"].values()
        )
        zero_decision_exact = all(
            row.get("decision_logits_exact_baseline") is True
            for row in records["ptv3_backbone_zero"].values()
        )
        if not (
            zero_ground_exact
            and zero_decision_exact
            and (causal.get("strict_bridge_gate") or {}).get(
                "ptv3_zero_exact_cached_baseline_every_record"
            )
            is True
        ):
            raise ValueError(f"PTv3-zero exact-baseline audit failed: {records_path}")
        seed_results[str(seed)] = {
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
            "ptv3_zero_ground_exact": zero_ground_exact,
            "ptv3_zero_decision_exact": zero_decision_exact,
            "frozen_integrity": report["frozen_integrity"],
            "dynamic_early_token_audit": report["v170_dynamic_early_token_audit"],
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
    frozen_ok = all(
        all(bool(value) for value in seed_results[str(seed)]["frozen_integrity"].values())
        for seed in SEEDS
    )
    zero_ok = all(
        seed_results[str(seed)]["ptv3_zero_ground_exact"] is True
        and seed_results[str(seed)]["ptv3_zero_decision_exact"] is True
        for seed in SEEDS
    )
    dynamic_ok = all(
        seed_results[str(seed)]["dynamic_early_token_audit"].get("passed") is True
        for seed in SEEDS
    )
    checks = {
        "mean_online_action_gain_positive": float(np.mean(gains)) > 0.0,
        "at_least_two_of_three_seeds_positive": sum(gain > 0.0 for gain in gains) >= 2,
        "no_seed_below_baseline_by_more_than_half_pp": min(gains) >= -0.005,
        "ptv3_zero_exact_baseline_all_seeds": zero_ok,
        "frozen_integrity_all_seeds": frozen_ok,
        "dynamic_early_token_audit_all_seeds": dynamic_ok,
    }
    output = {
        "schema": "nav3r-objectnav-v170-fast-three-seed-aggregate/v1",
        "interpretation": (
            "efficiency gate for starting paired ObjectNav baseline/correct; "
            "coordinate and wrong-scene controls intentionally deferred"
        ),
        "seed_results": seed_results,
        "mean_online_action_gain": float(np.mean(gains)),
        "positive_seed_count": int(sum(gain > 0.0 for gain in gains)),
        "scene_cluster_bootstrap": scene_bootstrap(scene_deltas),
        "checks": checks,
        "passed": all(checks.values()),
        "confidence_interval_is_reported_not_an_early_hard_gate": True,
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
