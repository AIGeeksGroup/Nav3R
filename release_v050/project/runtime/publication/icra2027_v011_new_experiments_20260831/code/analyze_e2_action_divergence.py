#!/usr/bin/env python3
"""Audit paired online behavior for the E2 commit-schedule experiment.

The primary E2 analyzer reports navigation metrics and schedule counters.  This
supplemental audit checks whether the fresh ``every_observation`` run actually
changed primitive actions or high-level decisions relative to the immutable
v187 ``defer_commit_until_translation`` control.  It reads only paths already
frozen in ``analysis.json`` and never edits source records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(entries: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for entry in entries:
        path = Path(entry["path"])
        expected_sha = entry.get("sha256")
        if expected_sha and sha256_file(path) != expected_sha:
            raise RuntimeError(f"record SHA256 mismatch: {path}")
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = row["identity_sha256"]
                if identity in rows:
                    raise RuntimeError(f"duplicate identity {identity} in {path}:{line_number}")
                rows[identity] = row
    return rows


def action_signature(row: dict[str, Any]) -> list[str]:
    return [str(item.get("action")) for item in row.get("action_trace", [])]


def decision_signature(row: dict[str, Any]) -> list[dict[str, Any]]:
    signature: list[dict[str, Any]] = []
    for item in row.get("decision_trace", []):
        target = item.get("target_world")
        if isinstance(target, list):
            target = [round(float(value), 5) for value in target]
        details = item.get("details") or {}
        signature.append(
            {
                "step": item.get("step"),
                "is_object_target": item.get("is_object_target"),
                "target_world_rounded_1e5": target,
                "selected_object_index": details.get("selected_object_index"),
                "selected_frontier_index": details.get("selected_frontier_index"),
            }
        )
    return signature


def first_difference(left: list[Any], right: list[Any]) -> int | None:
    for index, (left_item, right_item) in enumerate(zip(left, right)):
        if left_item != right_item:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    if analysis.get("status") != "passed":
        raise RuntimeError("primary E2 analysis must pass before paired action audit")
    provenance = analysis["provenance"]
    treatment = load_rows(provenance["treatment_record_files"])
    control = load_rows(provenance["control_record_files"])
    if set(treatment) != set(control):
        raise RuntimeError("treatment/control identity sets differ")

    differences: list[dict[str, Any]] = []
    action_exact_count = 0
    decision_exact_count = 0
    metric_exact_count = 0
    for identity in sorted(treatment):
        treatment_row = treatment[identity]
        control_row = control[identity]
        treatment_actions = action_signature(treatment_row)
        control_actions = action_signature(control_row)
        treatment_decisions = decision_signature(treatment_row)
        control_decisions = decision_signature(control_row)
        first_action_difference = first_difference(treatment_actions, control_actions)
        first_decision_difference = first_difference(treatment_decisions, control_decisions)
        if first_action_difference is None:
            action_exact_count += 1
        if first_decision_difference is None:
            decision_exact_count += 1

        scalar_fields = [
            "success_010m",
            "spl_010m",
            "success_025m",
            "spl_025m",
            "soft_spl",
            "final_dtg_m",
            "stop_called",
        ]
        scalar_deltas: dict[str, Any] = {}
        scalar_exact = True
        for field in scalar_fields:
            left = treatment_row.get(field)
            right = control_row.get(field)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                delta: Any = float(left) - float(right)
                if delta != 0.0:
                    scalar_exact = False
                scalar_deltas[field] = delta
            else:
                equal = left == right
                if not equal:
                    scalar_exact = False
                scalar_deltas[field] = {"treatment": left, "control": right, "equal": equal}
        if scalar_exact:
            metric_exact_count += 1

        if first_action_difference is not None or first_decision_difference is not None or not scalar_exact:
            differences.append(
                {
                    "identity_sha256": identity,
                    "scene_id": treatment_row.get("scene_id"),
                    "episode_id": treatment_row.get("episode_id"),
                    "object_category": treatment_row.get("object_category"),
                    "first_action_difference_index": first_action_difference,
                    "treatment_action_count": len(treatment_actions),
                    "control_action_count": len(control_actions),
                    "first_decision_difference_index": first_decision_difference,
                    "treatment_decision_count": len(treatment_decisions),
                    "control_decision_count": len(control_decisions),
                    "scalar_deltas_treatment_minus_control": scalar_deltas,
                    "treatment_schedule": treatment_row.get("zplusm_navigation_update_schedule"),
                    "control_schedule": control_row.get("zplusm_navigation_update_schedule"),
                    "treatment_map_commits": treatment_row.get("navigation_point_map_commit_requests"),
                    "control_map_commits": control_row.get("navigation_point_map_commit_requests"),
                }
            )

    episode_count = len(treatment)
    payload = {
        "schema": "nav3r-icra2027-v011-e2-action-divergence-audit/v1",
        "status": "passed",
        "source_analysis": {
            "path": str(args.analysis.resolve()),
            "sha256": sha256_file(args.analysis),
        },
        "episode_count": episode_count,
        "identity_set_exact": True,
        "primitive_action_trace_exact": {
            "count": action_exact_count,
            "rate": action_exact_count / episode_count,
        },
        "high_level_decision_signature_exact": {
            "count": decision_exact_count,
            "rate": decision_exact_count / episode_count,
            "target_coordinates_rounded_to": "1e-5 m",
        },
        "all_reported_scalar_metrics_exact": {
            "count": metric_exact_count,
            "rate": metric_exact_count / episode_count,
        },
        "different_episode_count": len(differences),
        "differences": differences,
        "interpretation_boundary": (
            "This audit measures paired behavioral divergence only. Exact or near-exact "
            "behavior does not prove the internal maps are identical; schedule counters and "
            "the primary E2 mechanism audit must be reported alongside it."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("status", "episode_count", "primitive_action_trace_exact", "high_level_decision_signature_exact", "different_episode_count")}))


if __name__ == "__main__":
    main()
