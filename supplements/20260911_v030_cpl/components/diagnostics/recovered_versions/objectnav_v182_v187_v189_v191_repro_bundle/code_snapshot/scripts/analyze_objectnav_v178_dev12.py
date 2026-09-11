#!/usr/bin/env python3
"""Paired baseline/correct analysis for the fixed 12-scene v178 panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = (
    "success_010m", "success_025m", "spl_010m", "spl_025m",
    "soft_spl", "final_dtg_m", "collision_per_action_rate",
)
BOOTSTRAP_SEED = 2026082201


def rows_under(path: Path, expected: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(float(row[name]) for row in rows) for name in METRICS}


def bootstrap(pairs: list[dict[str, Any]], metric: str) -> dict[str, float]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        by_scene[pair["scene_id"]].append(
            pair["correct"][metric] - pair["baseline"][metric]
        )
    values = np.asarray(
        [mean(by_scene[scene]) for scene in sorted(by_scene)], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.asarray(
        [mean(values[rng.integers(0, len(values), len(values))]) for _ in range(5000)]
    )
    return {
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "scene_count": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v178-dev12-preregistration/v1":
        raise RuntimeError("unexpected v178 dev12 preregistration")
    if prereg.get("created_before_navigation_outcomes") is not True:
        raise RuntimeError("v178 dev12 was not preregistered")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v178 dev12 conditions drifted")
    expected = len(prereg.get("indices") or [])
    if expected != 12:
        raise RuntimeError("v178 dev12 requires exactly 12 episodes")
    seed = int(prereg["selected_seed"])
    arms = {
        "baseline": rows_under(args.root / "baseline", expected),
        "correct": rows_under(args.root / f"seed{seed}_correct", expected),
    }
    for label, rows in arms.items():
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")
    indexed = {
        label: {str(row["identity_sha256"]): row for row in rows}
        for label, rows in arms.items()
    }
    if set(indexed["baseline"]) != set(indexed["correct"]):
        raise RuntimeError("baseline/correct identities do not pair")
    if len({row["scene_id"] for row in arms["baseline"]}) != 12:
        raise RuntimeError("development panel is not one episode per scene")

    active_decisions = 0
    exact_decisions = 0
    quality_open_fractions: list[float] = []
    for row in arms["correct"]:
        if row.get("point_adapter_kind") != "candidate_local_v178":
            raise RuntimeError("v178 adapter kind drifted")
        acceptance = row.get("v178_runtime_acceptance") or {}
        if not (
            acceptance.get("paired_objectnav_baseline_correct_eligible") is True
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and acceptance.get("candidate_level_early_hard_abstention") is True
            and acceptance.get("post_logit_residual_absent") is True
            and int(acceptance.get("seed", -1)) == seed
        ):
            raise RuntimeError("v178 runtime acceptance missing")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            active_decisions += 1
            exact_decisions += int(
                float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            )
            audit = details.get("v178_early_quality_gate_audit") or {}
            quality = audit.get("quality_gates") or {}
            if not (
                audit.get("schema")
                == "nav3r-mtu3d-ptv3-early-quality-gate-adapter/v178"
                and audit.get("candidate_level_hard_abstention") is True
                and audit.get("closed_candidate_exact_frozen_baseline") is True
                and set(audit.get("last_forward") or {}) == {"0", "1", "2"}
                and set(quality) == {"0", "1", "2"}
            ):
                raise RuntimeError("v178 live early-quality audit failed")
            quality_open_fractions.extend(
                float(value["quality_gate_open_fraction"])
                for value in quality.values()
            )
    if active_decisions < 1 or exact_decisions != active_decisions:
        raise RuntimeError("v178 point activation or decision exactness failed")
    if any(not 0.0 <= value <= 1.0 for value in quality_open_fractions):
        raise RuntimeError("v178 quality gate fraction is outside [0,1]")

    pairs = []
    for identity in sorted(indexed["baseline"]):
        base = indexed["baseline"][identity]
        correct = indexed["correct"][identity]
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": base["scene_id"],
                "episode_id": base["episode_id"],
                "object_category": base["object_category"],
                "baseline": {name: float(base[name]) for name in METRICS},
                "correct": {name: float(correct[name]) for name in METRICS},
            }
        )
    arm_metrics = {name: aggregate(rows) for name, rows in arms.items()}
    delta = {
        name: arm_metrics["correct"][name] - arm_metrics["baseline"][name]
        for name in METRICS
    }
    rescue_harm = {
        threshold: {
            "rescue": sum(
                pair["correct"][threshold] > pair["baseline"][threshold]
                for pair in pairs
            ),
            "harm": sum(
                pair["correct"][threshold] < pair["baseline"][threshold]
                for pair in pairs
            ),
        }
        for threshold in ("success_010m", "success_025m")
    }
    positive = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    output = {
        "schema": "nav3r-objectnav-v178-dev12-analysis/v1",
        "status": "passed",
        "role": "development_direction_evidence_not_final_hidden_test_claim",
        "selected_seed": seed,
        "episode_count": expected,
        "scene_count": 12,
        "video_count": 24,
        "active_point_decision_count": active_decisions,
        "decision_exact_baseline_count": exact_decisions,
        "mean_early_layer_quality_gate_open_fraction": mean(
            quality_open_fractions
        ),
        "baseline": arm_metrics["baseline"],
        "correct": arm_metrics["correct"],
        "correct_minus_baseline": delta,
        "scene_cluster_bootstrap_report_only": {
            name: bootstrap(pairs, name) for name in METRICS
        },
        "rescue_harm": rescue_harm,
        "positive_small_gain_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
            "bootstrap_ci_is_reported_not_a_hard_gate": True,
        },
        "controls_deferred_until_positive_correct_cloud_result": True,
        "pairs": pairs,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
