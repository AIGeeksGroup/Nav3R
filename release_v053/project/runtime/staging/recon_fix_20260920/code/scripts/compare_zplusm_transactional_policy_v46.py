#!/usr/bin/env python3
"""Predeclared train-only comparison of exact Stream3R transactional rollback."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


MINIMUM_OVERALL_ACCEPTANCE = 0.90
MINIMUM_PER_EPISODE_ACCEPTANCE = 0.75
MAXIMUM_TRANSACTIONAL_ACCEPTANCE_REGRESSION = 0.005


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row["identity_sha256"])
            if identity in records:
                raise RuntimeError(f"duplicate record identity: {identity}")
            records[identity] = row
    if not records:
        raise RuntimeError(f"no records under {root}")
    return records


def rollout_sha256(record: Mapping[str, Any]) -> str:
    payload = {
        "identity_sha256": record["identity_sha256"],
        "scene_id": record["scene_id"],
        "episode_id": record["episode_id"],
        "decision_count": record["decision_count"],
        "steps": record["steps"],
        "actions": [row["action"] for row in record["action_trace"]],
        "final_dtg_m": record["final_dtg_m"],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def point_runtimes(record: Mapping[str, Any]):
    for action in record["action_trace"]:
        for key in ("scan_update", "navigation_point_update"):
            update = action.get(key)
            if isinstance(update, Mapping):
                runtime = update.get("zplusm_runtime")
                if isinstance(runtime, Mapping):
                    yield runtime


def rollback_audit(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rejected = []
    for record in records.values():
        rejected.extend(
            runtime
            for runtime in point_runtimes(record)
            if runtime.get("zplusm_update_accepted") is False
        )
    return {
        "rejected_update_count": len(rejected),
        "every_rejection_restored_last_accepted_stream_state": bool(rejected)
        and all(
            runtime.get("stream_session_rolled_back_after_rejection") is True
            for runtime in rejected
        ),
        "no_rejection_reset_stream_session": bool(rejected)
        and all(
            runtime.get("stream_session_reset_after_rejection") is False
            for runtime in rejected
        ),
    }


def summarize(root: Path) -> dict[str, Any]:
    quality = read_json(root / "zplusm_quality.json")
    diagnostic = read_json(root / "zplusm_rejection_diagnostic.json")
    per_episode = [float(row["acceptance_rate"]) for row in diagnostic["episodes"]]
    return {
        "episode_count": len(per_episode),
        "attempted_updates": int(diagnostic["combined"]["valid_update_attempts"]),
        "accepted_updates": int(diagnostic["combined"]["accepted"]),
        "acceptance_rate": float(diagnostic["combined"]["acceptance_rate"]),
        "minimum_episode_acceptance": min(per_episode),
        "quality_gates": dict(quality["gates"]),
        "accepted_metrics": quality["accepted_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--transactional-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference_records = read_records(args.reference_root)
    transactional_records = read_records(args.transactional_root)
    reference = summarize(args.reference_root)
    transactional = summarize(args.transactional_root)
    audit = rollback_audit(transactional_records)
    same_identities = sorted(reference_records) == sorted(transactional_records)
    identical_rollouts = same_identities and all(
        rollout_sha256(reference_records[identity])
        == rollout_sha256(transactional_records[identity])
        for identity in reference_records
    )
    transactional_eligible = (
        transactional["episode_count"] == 6
        and transactional["acceptance_rate"] >= MINIMUM_OVERALL_ACCEPTANCE
        and transactional["minimum_episode_acceptance"]
        >= MINIMUM_PER_EPISODE_ACCEPTANCE
        and all(transactional["quality_gates"].values())
        and audit["every_rejection_restored_last_accepted_stream_state"]
        and audit["no_rejection_reset_stream_session"]
    )
    noninferior = (
        transactional["acceptance_rate"]
        >= reference["acceptance_rate"]
        - MAXIMUM_TRANSACTIONAL_ACCEPTANCE_REGRESSION
    )
    selected = (
        "rollback_last_accepted_state"
        if transactional_eligible and noninferior
        else "reset_recent_pair"
    )
    gates = {
        "same_six_train_episode_identities": same_identities,
        "baseline_navigation_rollouts_bitwise_equivalent": identical_rollouts,
        "transactional_policy_passed_quality": transactional_eligible,
        "transactional_acceptance_noninferior_within_0_5pp": noninferior,
    }
    output = {
        "schema": "nav3r-zplusm-transactional-policy-comparison/v46",
        "status": "pass" if all(gates.values()) else "fail",
        "selected_policy": selected,
        "selection_uses_navigation_labels_or_metrics": False,
        "selection_rule_predeclared_before_transactional_pilot": True,
        "predeclared_thresholds": {
            "minimum_overall_acceptance": MINIMUM_OVERALL_ACCEPTANCE,
            "minimum_per_episode_acceptance": MINIMUM_PER_EPISODE_ACCEPTANCE,
            "maximum_transactional_acceptance_regression": (
                MAXIMUM_TRANSACTIONAL_ACCEPTANCE_REGRESSION
            ),
        },
        "gates": gates,
        "transactional_rollback_audit": audit,
        "reference_reset_recent_pair": reference,
        "transactional": transactional,
        "episode_identities": sorted(transactional_records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
