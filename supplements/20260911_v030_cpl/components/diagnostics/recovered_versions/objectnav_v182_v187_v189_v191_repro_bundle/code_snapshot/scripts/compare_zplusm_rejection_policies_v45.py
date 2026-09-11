#!/usr/bin/env python3
"""Compare predeclared ZPlusM rejection-state policies without navigation labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


POLICIES = (
    "reset_recent_pair",
    "retain_rejected_state",
    "reset_last_accepted_anchor",
)
SELECTABLE_POLICIES = (
    "reset_recent_pair",
    "reset_last_accepted_anchor",
)
MINIMUM_OVERALL_ACCEPTANCE = 0.90
MINIMUM_PER_EPISODE_ACCEPTANCE = 0.75
MINIMUM_CHANGE_ADVANTAGE_TO_REPLACE_PASSING_DEFAULT = 0.005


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
                raise RuntimeError(f"duplicate v45 record identity: {identity}")
            records[identity] = row
    if not records:
        raise RuntimeError(f"no v45 records under {root}")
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


def select_policy(summaries: Mapping[str, Mapping[str, Any]]) -> tuple[str | None, dict[str, Any]]:
    eligibility = {}
    for policy in POLICIES:
        value = summaries[policy]
        quality_gates = dict(value["quality_gates"])
        eligibility[policy] = {
            "not_diagnostic_only": policy in SELECTABLE_POLICIES,
            "overall_acceptance_ge_0_90": (
                float(value["acceptance_rate"]) >= MINIMUM_OVERALL_ACCEPTANCE
            ),
            "every_quality_gate_passed": all(quality_gates.values()),
            "minimum_episode_acceptance_ge_0_75": (
                float(value["minimum_episode_acceptance"])
                >= MINIMUM_PER_EPISODE_ACCEPTANCE
            ),
        }
        eligibility[policy]["eligible"] = all(eligibility[policy].values())

    current = summaries["reset_recent_pair"]
    anchor = summaries["reset_last_accepted_anchor"]
    current_ok = bool(eligibility["reset_recent_pair"]["eligible"])
    anchor_ok = bool(eligibility["reset_last_accepted_anchor"]["eligible"])
    selected = None
    if current_ok and anchor_ok:
        advantage = float(anchor["acceptance_rate"]) - float(
            current["acceptance_rate"]
        )
        selected = (
            "reset_last_accepted_anchor"
            if advantage >= MINIMUM_CHANGE_ADVANTAGE_TO_REPLACE_PASSING_DEFAULT
            else "reset_recent_pair"
        )
    elif current_ok:
        selected = "reset_recent_pair"
    elif anchor_ok:
        selected = "reset_last_accepted_anchor"
    return selected, eligibility


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries: dict[str, dict[str, Any]] = {}
    identities: dict[str, list[str]] = {}
    rollout_hashes: dict[str, dict[str, str]] = {}
    for policy in POLICIES:
        policy_root = args.root / policy
        quality = read_json(policy_root / "zplusm_quality.json")
        diagnostic = read_json(policy_root / "zplusm_rejection_diagnostic.json")
        records = read_records(policy_root)
        identities[policy] = sorted(records)
        rollout_hashes[policy] = {
            identity: rollout_sha256(record)
            for identity, record in sorted(records.items())
        }
        per_episode = [
            float(row["acceptance_rate"]) for row in diagnostic["episodes"]
        ]
        summaries[policy] = {
            "episode_count": len(records),
            "attempted_updates": int(
                diagnostic["combined"]["valid_update_attempts"]
            ),
            "accepted_updates": int(diagnostic["combined"]["accepted"]),
            "acceptance_rate": float(diagnostic["combined"]["acceptance_rate"]),
            "minimum_episode_acceptance": min(per_episode),
            "quality_gates": dict(quality["gates"]),
            "accepted_metrics": quality["accepted_metrics"],
            "acceptance_by_reconstruction_input_source": diagnostic["combined"].get(
                "acceptance_by_reconstruction_input_source", {}
            ),
            "acceptance_by_reconstruction_motion": diagnostic["combined"].get(
                "acceptance_by_reconstruction_motion", {}
            ),
            "navigation_labels_used_for_policy_selection": False,
        }
    reference = identities[POLICIES[0]]
    identical_episodes = all(identities[policy] == reference for policy in POLICIES)
    identical_rollouts = all(
        rollout_hashes[policy] == rollout_hashes[POLICIES[0]]
        for policy in POLICIES[1:]
    )
    selected, eligibility = select_policy(summaries)
    gates = {
        "same_six_episode_identities": identical_episodes and len(reference) == 6,
        "baseline_navigation_rollouts_bitwise_equivalent": identical_rollouts,
        "a_selectable_policy_passed_predeclared_quality": selected is not None,
    }
    output = {
        "schema": "nav3r-zplusm-rejection-state-policy-comparison/v45",
        "status": "pass" if all(gates.values()) else "fail",
        "selected_policy": selected,
        "selection_uses_navigation_labels_or_metrics": False,
        "retain_rejected_state_is_diagnostic_only": True,
        "predeclared_thresholds": {
            "minimum_overall_acceptance": MINIMUM_OVERALL_ACCEPTANCE,
            "minimum_per_episode_acceptance": MINIMUM_PER_EPISODE_ACCEPTANCE,
            "minimum_anchor_advantage_to_replace_passing_default": (
                MINIMUM_CHANGE_ADVANTAGE_TO_REPLACE_PASSING_DEFAULT
            ),
        },
        "gates": gates,
        "eligibility": eligibility,
        "policies": summaries,
        "episode_identities": reference,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
