#!/usr/bin/env python3
"""Audit and analyze the preregistered v175 bounded-source ObjectNav pilot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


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
    rows = [
        json.loads(line)
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def metric(row: dict[str, Any], name: str) -> float:
    if name == "collision_per_action_rate":
        value = float(row["collisions"]) / max(int(row["steps"]), 1)
    else:
        value = float(row[name])
    if not math.isfinite(value):
        raise RuntimeError(f"non-finite {name}")
    return value


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(metric(row, name) for row in rows) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--amendment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v175-two-scene-preregistration/v1":
        raise RuntimeError("unexpected v175 pilot preregistration schema")
    if prereg.get("created_before_objectnav_outcomes") is not True:
        raise RuntimeError("v175 outcomes predate preregistration")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v175 first pilot condition set drifted")
    if prereg.get("learned_trust_parameters_used") is not False:
        raise RuntimeError("v175 pilot must not use the failed learned hard gate")
    amendment = None
    if args.amendment is not None:
        amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
        if not (
            amendment.get("schema")
            == "nav3r-objectnav-v175-preregistration-amendment/v1"
            and amendment.get("created_before_recovered_correct_outcomes") is True
            and amendment.get("failure_class")
            == "implementation_missing_runtime_decision_index"
            and amendment.get("baseline_completed_before_fix") is True
            and amendment.get("correct_completed_episode_count_before_fix") == 0
            and amendment.get("model_data_protocol_or_threshold_changed") is False
            and amendment.get("recovery_scope") == "correct_arm_only_gpu5"
        ):
            raise RuntimeError("invalid v175 implementation-only amendment")
    expected = len(prereg.get("indices") or [])
    if expected != 2:
        raise RuntimeError("v175 first pilot requires exactly two episodes")

    baseline_rows = read_rows(args.root / "baseline", expected)
    correct_rows = read_rows(args.root / "correct", expected)
    for label, rows in (("baseline", baseline_rows), ("correct", correct_rows)):
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")

    baseline = {str(row["identity_sha256"]): row for row in baseline_rows}
    correct = {str(row["identity_sha256"]): row for row in correct_rows}
    if set(baseline) != set(correct) or len(baseline) != expected:
        raise RuntimeError("v175 baseline/correct episode pairing failed")

    active = 0
    nonzero = 0
    decision_exact = 0
    zplusm_seen = 0
    zplusm_accepted = 0
    for row in correct_rows:
        if row.get("point_adapter_kind") != "candidate_local_v172":
            raise RuntimeError("v175 must deploy the audited v172 bounded source")
        acceptance = row.get("v172_runtime_acceptance") or {}
        if not (
            acceptance.get("schema")
            == "nav3r-v175-always-open-bounded-source-pilot-acceptance/v1"
            and acceptance.get("role")
            == "two_episode_direction_pilot_not_formal_efficacy"
            and acceptance.get("learned_trust_parameters_used") is False
            and acceptance.get("bounded_source_gate_mode")
            == "raw_always_open_when_local_evidence_exists"
            and float(acceptance.get("heldout_train_online_action_gain", 0.0)) > 0.0
            and int(acceptance.get("heldout_train_rescue_count", 0))
            > int(acceptance.get("heldout_train_harm_count", 0))
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and acceptance.get("ptv3_zero_exact_frozen_baseline") is True
        ):
            raise RuntimeError("v175 bounded-source runtime acceptance is missing")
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
    if active < 1 or nonzero < 1 or decision_exact != active:
        raise RuntimeError("v175 point activation/delta/decision invariants failed")

    summaries = {
        "baseline": summarize(baseline_rows),
        "correct": summarize(correct_rows),
    }
    delta = {
        name: summaries["correct"][name] - summaries["baseline"][name]
        for name in METRICS
    }
    positive = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    pairs = [
        {
            "identity_sha256": identity,
            "scene_id": baseline[identity]["scene_id"],
            "episode_id": baseline[identity]["episode_id"],
            "object_category": baseline[identity]["object_category"],
            "baseline": {name: metric(baseline[identity], name) for name in METRICS},
            "correct": {name: metric(correct[identity], name) for name in METRICS},
        }
        for identity in sorted(baseline)
    ]
    output = {
        "schema": "nav3r-objectnav-v175-two-scene-analysis/v1",
        "status": "passed",
        "role": "chain_and_direction_pilot_not_final_efficacy_evidence",
        "episode_count": expected,
        "video_count": len(baseline_rows) + len(correct_rows),
        "active_point_decision_count": active,
        "nonzero_bounded_source_decision_count": nonzero,
        "decision_exact_baseline_count": decision_exact,
        "zplusm_runtime_observation_count": zplusm_seen,
        "zplusm_update_acceptance_rate": (
            zplusm_accepted / zplusm_seen if zplusm_seen else None
        ),
        "baseline": summaries["baseline"],
        "correct": summaries["correct"],
        "correct_minus_baseline": delta,
        "pairs": pairs,
        "expand_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
        },
        "controls_deferred_until_positive_correct_cloud_result": True,
        "implementation_amendment": amendment,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
