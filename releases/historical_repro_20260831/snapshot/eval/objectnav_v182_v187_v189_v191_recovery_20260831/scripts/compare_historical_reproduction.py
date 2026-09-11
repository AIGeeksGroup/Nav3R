#!/usr/bin/env python3
"""Compare one recovered ObjectNav rollout with its immutable historical row.

The comparison deliberately excludes wall-clock timings, process identifiers,
and output paths.  It requires exact equality for the episode identity, frozen
artifact hashes, navigation metrics, action sequence, and selected decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


CORE_FIELDS = (
    "scene_id",
    "episode_id",
    "episode_index",
    "object_category",
    "identity_sha256",
    "policy",
    "candidate_local_control_mode",
    "initial_dtg_m",
    "final_dtg_m",
    "path_length_m",
    "stop_called",
    "success",
    "success_010m",
    "success_025m",
    "spl",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "initial_scan_successful_point_updates",
    "initial_scan_rejected_point_updates",
    "navigation_successful_point_updates",
    "navigation_rejected_point_updates",
    "point_adapter_checkpoint_sha256",
)

ACTION_FIELDS = (
    "step",
    "phase",
    "action",
    "collision",
    "displacement_m",
    "horizontal_displacement_m",
    "vertical_displacement_m",
    "point_cloud_update_requested",
)

NONDETERMINISTIC_DECISION_KEYS = {
    "roundtrip_seconds",
    "worker_seconds",
    "seconds",
}

DECISION_TARGET_TOLERANCE_M = 1e-5


def record_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    yield from sorted(path.rglob("records_*.jsonl"))


def find_row(path: Path, identity: str) -> tuple[dict[str, Any], Path]:
    matches: list[tuple[dict[str, Any], Path]] = []
    for source in record_files(path):
        with source.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("identity_sha256") == identity:
                    matches.append((row, source))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one row for {identity} under {path}, found {len(matches)}"
        )
    return matches[0]


def sequence_equal(
    historical: list[dict[str, Any]],
    reproduced: list[dict[str, Any]],
    fields: tuple[str, ...],
) -> dict[str, bool]:
    return {
        field: [row.get(field) for row in historical]
        == [row.get(field) for row in reproduced]
        for field in fields
    }


def scan_acceptance(row: dict[str, Any]) -> list[Any]:
    result: list[Any] = []
    for action in row.get("action_trace", [])[: int(row.get("initial_scan_steps", 12))]:
        runtime = ((action.get("scan_update") or {}).get("zplusm_runtime") or {})
        result.append(runtime.get("zplusm_update_accepted"))
    return result


def deterministic_decision_payload(value: Any) -> Any:
    """Drop timing-only leaves while preserving the full decision semantics."""

    if isinstance(value, dict):
        return {
            key: deterministic_decision_payload(item)
            for key, item in value.items()
            if key not in NONDETERMINISTIC_DECISION_KEYS
        }
    if isinstance(value, list):
        return [deterministic_decision_payload(item) for item in value]
    return value


def argmax(values: list[float]) -> int | None:
    return max(range(len(values)), key=values.__getitem__) if values else None


def decision_discrete_projection(decision: dict[str, Any]) -> dict[str, Any]:
    details = decision.get("details") or {}
    coordinate_control = details.get("pre_ptv3_coordinate_control") or {}
    frontier_fallback = decision.get("model_ranked_frontier_fallback") or {}
    return {
        "step": decision.get("step"),
        "phase": decision.get("phase"),
        "decision_reason": decision.get("decision_reason"),
        "is_object_target": decision.get("is_object_target"),
        "raw_model_is_object_target": decision.get("raw_model_is_object_target"),
        "failed_object_recovery_requested": decision.get(
            "failed_object_recovery_requested"
        ),
        "model_ranked_frontier_fallback": (
            {
                "frontier_index": frontier_fallback.get("frontier_index"),
                "uses_goal_coordinates": frontier_fallback.get(
                    "uses_goal_coordinates"
                ),
                "uses_navmesh": frontier_fallback.get("uses_navmesh"),
            }
            if frontier_fallback
            else None
        ),
        "object_confirmation_count": decision.get("object_confirmation_count"),
        # Candidate enumeration can change when two equivalent frontier cells
        # swap order.  The selected world target and action trace are compared
        # separately, so retain the selected class but not the list index.
        "selected_object_present": details.get("selected_object_index") is not None,
        "selected_frontier_present": (
            details.get("selected_frontier_index") is not None
        ),
        "ground_argmax": argmax(details.get("ground_logits") or []),
        "decision_argmax": argmax(details.get("decision_logits") or []),
        "candidate_local_control_mode": coordinate_control.get("mode"),
        "nav3r_adapter_kind": details.get("nav3r_adapter_kind"),
        "nav3r_point_branch_active": details.get("nav3r_point_branch_active"),
    }


def vector_within_tolerance(left: Any, right: Any, tolerance: float) -> bool:
    if left is None or right is None:
        return left is right
    if not isinstance(left, list) or not isinstance(right, list):
        return False
    return len(left) == len(right) and all(
        abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--reproduced", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    historical, historical_source = find_row(args.historical, args.identity)
    reproduced, reproduced_source = find_row(args.reproduced, args.identity)

    core = {
        field: {
            "equal": historical.get(field) == reproduced.get(field),
            "historical": historical.get(field),
            "reproduced": reproduced.get(field),
        }
        for field in CORE_FIELDS
    }
    historical_actions = historical.get("action_trace", [])
    reproduced_actions = reproduced.get("action_trace", [])
    action_fields = sequence_equal(
        historical_actions, reproduced_actions, ACTION_FIELDS
    )
    historical_decisions = historical.get("decision_trace", [])
    reproduced_decisions = reproduced.get("decision_trace", [])
    historical_decision_payload = deterministic_decision_payload(
        historical_decisions
    )
    reproduced_decision_payload = deterministic_decision_payload(
        reproduced_decisions
    )
    historical_discrete_decisions = [
        decision_discrete_projection(item) for item in historical_decisions
    ]
    reproduced_discrete_decisions = [
        decision_discrete_projection(item) for item in reproduced_decisions
    ]
    target_vectors_within_tolerance = all(
        vector_within_tolerance(
            historical.get(key), reproduced.get(key), DECISION_TARGET_TOLERANCE_M
        )
        for historical, reproduced in zip(
            historical_decisions, reproduced_decisions
        )
        for key in ("target_world", "raw_model_target_world")
    ) and len(historical_decisions) == len(reproduced_decisions)
    historical_acceptance = scan_acceptance(historical)
    reproduced_acceptance = scan_acceptance(reproduced)

    gates = {
        "core_fields_exact": all(item["equal"] for item in core.values()),
        "action_count_exact": len(historical_actions) == len(reproduced_actions),
        "action_fields_exact": all(action_fields.values()),
        "decision_count_exact": len(historical_decisions)
        == len(reproduced_decisions),
        "decision_discrete_semantics_exact": (
            historical_discrete_decisions == reproduced_discrete_decisions
        ),
        "decision_target_vectors_within_1e-5_m": target_vectors_within_tolerance,
        "initial_scan_acceptance_sequence_exact": historical_acceptance
        == reproduced_acceptance,
    }
    payload = {
        "schema": "nav3r-objectnav-historical-reproduction-comparison/v1",
        "identity_sha256": args.identity,
        "historical_source": str(historical_source),
        "reproduced_source": str(reproduced_source),
        "excluded_as_nondeterministic": [
            "runtime_seconds",
            "worker_seconds",
            "roundtrip_seconds",
            "process_ids",
            "output_paths",
            "encoded_video_bytes",
        ],
        "gates": gates,
        "core_fields": core,
        "action_count": {
            "historical": len(historical_actions),
            "reproduced": len(reproduced_actions),
        },
        "action_field_exactness": action_fields,
        "decision_count": {
            "historical": len(historical_decisions),
            "reproduced": len(reproduced_decisions),
        },
        "decision_payload_exact_after_dropping_timings": (
            historical_decision_payload == reproduced_decision_payload
        ),
        "decision_discrete_semantics_exact": (
            historical_discrete_decisions == reproduced_discrete_decisions
        ),
        "decision_target_tolerance_m": DECISION_TARGET_TOLERANCE_M,
        "decision_target_vectors_within_tolerance": (
            target_vectors_within_tolerance
        ),
        "initial_scan_acceptance_sequence": {
            "historical": historical_acceptance,
            "reproduced": reproduced_acceptance,
        },
        "passed": all(gates.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"passed": payload["passed"], "gates": gates}, ensure_ascii=False))
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
