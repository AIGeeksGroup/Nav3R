#!/usr/bin/env python3
"""Paired analysis for the fixed 12-scene v175 development panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = {
    "success_010m": True,
    "success_025m": True,
    "spl_010m": True,
    "spl_025m": True,
    "soft_spl": True,
    "final_dtg_m": False,
    "collision_per_action_rate": False,
}
BOOTSTRAP_SEED = 2026082117


def rows_under(path: Path, expected: int) -> list[dict[str, Any]]:
    files = sorted(path.rglob("records_*.jsonl"))
    rows = [
        json.loads(line)
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def value(row: dict[str, Any], name: str) -> float:
    if name == "collision_per_action_rate":
        result = float(row["collisions"]) / max(int(row["steps"]), 1)
    else:
        result = float(row[name])
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite {name}")
    return result


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(value(row, name) for row in rows) for name in METRICS}


def bootstrap(pairs: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    direction = 1.0 if METRICS[metric] else -1.0
    for pair in pairs:
        by_scene[pair["scene_id"]].append(
            direction * (pair["correct"][metric] - pair["baseline"][metric])
        )
    values = np.asarray(
        [mean(by_scene[scene]) for scene in sorted(by_scene)], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(values), size=(100_000, len(values)))
    samples = values[draws].mean(axis=1)
    return {
        "benefit_orientation": "larger_is_better" if direction > 0 else "smaller_is_better",
        "benefit_estimate": float(values.mean()),
        "benefit_ci95": [
            float(np.quantile(samples, 0.025)),
            float(np.quantile(samples, 0.975)),
        ],
        "scene_count": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v175-dev12-preregistration/v1":
        raise RuntimeError("unexpected v175 dev12 preregistration")
    if prereg.get("created_before_navigation_outcomes") is not True:
        raise RuntimeError("v175 dev12 was not preregistered")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v175 dev12 conditions drifted")
    if prereg.get("learned_trust_parameters_used") is not False:
        raise RuntimeError("v175 dev12 must use the fixed bounded source")
    expected = len(prereg.get("indices") or [])
    if expected != 12:
        raise RuntimeError("v175 dev12 requires exactly 12 episodes")

    arms = {
        "baseline": rows_under(args.root / "baseline", expected),
        "correct": rows_under(args.root / "correct", expected),
    }
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for label, rows in arms.items():
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        indexed[label] = {str(row["identity_sha256"]): row for row in rows}
        if len(indexed[label]) != expected:
            raise RuntimeError(f"{label}: duplicate episode identity")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")
    if set(indexed["baseline"]) != set(indexed["correct"]):
        raise RuntimeError("baseline/correct identities do not pair")
    if len({row["scene_id"] for row in arms["baseline"]}) != 12:
        raise RuntimeError("development panel is not one episode per scene")

    active = nonzero = decision_exact = 0
    zplusm_seen = zplusm_accepted = 0
    depth_p90: list[float] = []
    for row in arms["correct"]:
        if row.get("point_adapter_kind") != "candidate_local_v172":
            raise RuntimeError("v175 adapter kind drifted")
        acceptance = row.get("v172_runtime_acceptance") or {}
        if not (
            acceptance.get("schema")
            == "nav3r-v175-always-open-bounded-source-pilot-acceptance/v1"
            and acceptance.get("learned_trust_parameters_used") is False
            and acceptance.get("bounded_source_gate_mode")
            == "raw_always_open_when_local_evidence_exists"
            and float(acceptance.get("heldout_train_online_action_gain", 0.0)) > 0.0
            and int(acceptance.get("heldout_train_rescue_count", 0))
            > int(acceptance.get("heldout_train_harm_count", 0))
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and acceptance.get("ptv3_zero_exact_frozen_baseline") is True
        ):
            raise RuntimeError("v175 runtime acceptance missing")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            audit = details.get("v172_onpolicy_trust_audit") or {}
            trust = audit.get("last_trust_forward") or {}
            if not (
                audit.get("schema")
                == "nav3r-mtu3d-ptv3-onpolicy-trust-adapter/v172"
                and audit.get("v171_early_token_source_frozen") is True
                and audit.get("decision_logits_exact_baseline") is True
                and audit.get("ptv3_zero_exact_frozen_baseline") is True
                and trust.get("schema") == "nav3r-v172-forward-audit/v1"
                and trust.get("gate_mode") == "raw"
                and trust.get("inactive_class_ground_delta_exact_zero") is True
                and trust.get("decision_logits_exact_baseline") is True
            ):
                raise RuntimeError("v175 live bounded-source audit failed")
            active += 1
            nonzero += int(float(trust.get("applied_delta_max_abs", 0.0)) > 0.0)
            decision_exact += int(
                float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            )
            runtime = decision.get("zplusm_runtime") or {}
            if runtime:
                zplusm_seen += 1
                zplusm_accepted += int(runtime.get("zplusm_update_accepted") is True)
                if runtime.get("metric_depth_error_p90_m") is not None:
                    depth_p90.append(float(runtime["metric_depth_error_p90_m"]))
    if active < 1 or nonzero < 1 or decision_exact != active:
        raise RuntimeError("v175 point activation/delta/decision invariants failed")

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
                "baseline": {name: value(base, name) for name in METRICS},
                "correct": {name: value(correct, name) for name in METRICS},
            }
        )
    summaries = {name: aggregate(rows) for name, rows in arms.items()}
    delta = {
        name: summaries["correct"][name] - summaries["baseline"][name]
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
        "schema": "nav3r-objectnav-v175-dev12-analysis/v1",
        "status": "passed",
        "role": "development_direction_evidence_not_final_hidden_test_claim",
        "episode_count": expected,
        "scene_count": 12,
        "video_count": 24,
        "active_point_decision_count": active,
        "nonzero_bounded_source_decision_count": nonzero,
        "decision_exact_baseline_count": decision_exact,
        "zplusm_runtime_observation_count": zplusm_seen,
        "zplusm_update_acceptance_rate": (
            zplusm_accepted / zplusm_seen if zplusm_seen else None
        ),
        "zplusm_depth_error_p90_max_m": max(depth_p90) if depth_p90 else None,
        "baseline": summaries["baseline"],
        "correct": summaries["correct"],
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
