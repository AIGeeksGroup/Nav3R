#!/usr/bin/env python3
"""Analyze the preregistered baseline/correct-only v170 ObjectNav pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


SEEDS = (42, 123, 777)
METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    files = sorted(path.rglob("records_*.jsonl"))
    if not files:
        raise RuntimeError(f"no records found under {path}")
    rows = [
        json.loads(line)
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def action_names(row: dict[str, Any]) -> list[str]:
    return [str(step["action"]) for step in row["action_trace"]]


def first_divergence(left: dict[str, Any], right: dict[str, Any]) -> int | None:
    lhs, rhs = action_names(left), action_names(right)
    for index, pair in enumerate(zip(lhs, rhs)):
        if pair[0] != pair[1]:
            return index
    return None if len(lhs) == len(rhs) else min(len(lhs), len(rhs))


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {metric: mean(float(row[metric]) for row in rows) for metric in METRICS}


def validate_videos(rows: list[dict[str, Any]], label: str) -> None:
    for row in rows:
        video = Path(row["video"])
        if not video.is_file() or video.stat().st_size <= 1000:
            raise RuntimeError(f"{label}: missing/truncated video {video}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v170-two-scene-preregistration/v1":
        raise RuntimeError("unexpected v170 pilot preregistration schema")
    if prereg.get("created_before_objectnav_outcomes") is not True:
        raise RuntimeError("v170 pilot was not preregistered before outcomes")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v170 efficiency pilot condition set drifted")
    expected = len(prereg.get("indices") or [])
    if expected != 2:
        raise RuntimeError("v170 first online pilot must contain exactly two episodes")

    baseline_rows = read_rows(args.root / "baseline", expected)
    validate_videos(baseline_rows, "baseline")
    if any(row.get("status") != "complete" for row in baseline_rows):
        raise RuntimeError("baseline contains incomplete episodes")
    baseline = {str(row["identity_sha256"]): row for row in baseline_rows}
    if len(baseline) != expected:
        raise RuntimeError("baseline episode identities are not unique")

    per_seed: dict[str, Any] = {}
    pairs: list[dict[str, Any]] = []
    active_decision_count = 0
    for seed in SEEDS:
        rows = read_rows(args.root / f"seed{seed}_correct", expected)
        validate_videos(rows, f"seed{seed}_correct")
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"seed{seed}: incomplete correct-cloud episode")
        indexed = {str(row["identity_sha256"]): row for row in rows}
        if set(indexed) != set(baseline):
            raise RuntimeError(f"seed{seed}: baseline/correct identities do not pair")
        for row in rows:
            if row.get("candidate_local_control_mode") != "none":
                raise RuntimeError(f"seed{seed}: unexpected point control")
            if row.get("point_adapter_kind") != "candidate_local_v170":
                raise RuntimeError(f"seed{seed}: wrong adapter kind")
            acceptance = row.get("v170_runtime_acceptance") or {}
            if not (
                acceptance.get("three_seed_fast_gate_passed") is True
                and acceptance.get("paired_objectnav_pilot_eligible") is True
                and acceptance.get("full_causal_specificity_claim_eligible") is False
            ):
                raise RuntimeError(f"seed{seed}: v170 runtime acceptance missing")
            row_active = 0
            for decision in row.get("decision_trace") or []:
                details = decision.get("details") or {}
                if details.get("nav3r_point_branch_active") is not True:
                    continue
                audit = details.get("v170_early_token_srt_audit") or {}
                if not (
                    audit.get("schema")
                    == "nav3r-mtu3d-ptv3-early-token-srt-adapter/v170"
                    and audit.get("zero_based_injection_layers") == [0, 1, 2]
                    and audit.get("post_logit_residual_used") is False
                    and set(audit.get("last_forward") or {}) == {"0", "1", "2"}
                ):
                    raise RuntimeError(f"seed{seed}: early-token decision audit failed")
                row_active += 1
            if row_active < 1:
                raise RuntimeError(f"seed{seed}: episode never activated point branch")
            active_decision_count += row_active
        metrics = summarize(rows)
        deltas = {
            metric: mean(
                float(indexed[identity][metric]) - float(baseline[identity][metric])
                for identity in baseline
            )
            for metric in METRICS
        }
        per_seed[str(seed)] = {"correct": metrics, "correct_minus_baseline": deltas}
        for identity, base in baseline.items():
            correct = indexed[identity]
            pairs.append(
                {
                    "seed": seed,
                    "identity_sha256": identity,
                    "scene_id": base["scene_id"],
                    "episode_id": base["episode_id"],
                    "object_category": base["object_category"],
                    "first_action_divergence": first_divergence(correct, base),
                    "metrics": {
                        "baseline": {m: float(base[m]) for m in METRICS},
                        "correct": {m: float(correct[m]) for m in METRICS},
                    },
                }
            )

    pooled_delta = {
        metric: mean(
            item["metrics"]["correct"][metric]
            - item["metrics"]["baseline"][metric]
            for item in pairs
        )
        for metric in METRICS
    }
    positive_navigation_signal = bool(
        pooled_delta["success_025m"] > 0.0
        or pooled_delta["spl_025m"] > 0.0
        or (
            pooled_delta["soft_spl"] > 0.0
            and pooled_delta["final_dtg_m"] < 0.0
        )
    )
    report = {
        "schema": "nav3r-objectnav-v170-two-scene-analysis/v1",
        "status": "passed",
        "role": "chain_and_direction_pilot_not_final_efficacy_evidence",
        "episode_count": expected,
        "seed_episode_pair_count": len(pairs),
        "video_count": len(baseline_rows) + len(pairs),
        "active_point_decision_count": active_decision_count,
        "baseline": summarize(baseline_rows),
        "per_seed": per_seed,
        "pooled_correct_minus_baseline": pooled_delta,
        "expand_to_twelve_scene_gate": {
            "definition": (
                "positive mean SR@0.25 or SPL@0.25, or jointly positive "
                "SoftSPL and lower final DTG; controls remain deferred"
            ),
            "passed": positive_navigation_signal,
        },
        "coordinate_and_wrong_scene_controls_deferred": True,
        "pairs": pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
