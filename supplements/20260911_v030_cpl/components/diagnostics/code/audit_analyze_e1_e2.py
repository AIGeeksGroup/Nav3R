#!/usr/bin/env python3
"""Fail-closed audit and paired analysis for the E1/E2 single-variable removals."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from analyze_stop_latency_e0 import (
    SUMMARY_METRICS,
    audit_archived_formulas,
    compare,
    derive_row,
    read_rows,
    sha256_file,
    summarize,
)


ADAPTER_SHA256 = "39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b"
TASK_SHA256 = "ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45"


def parse_indices(specification: str, size: int) -> list[int]:
    values: list[int] = []
    for part in specification.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            first, last = (int(value) for value in token.split("-", 1))
            values.extend(range(first, last + 1))
        else:
            values.append(int(token))
    if not values or len(values) != len(set(values)) or not all(0 <= x < size for x in values):
        raise RuntimeError("invalid selection indices")
    return values


def selection_ids(path: Path, specification: str) -> tuple[dict[str, Any], list[int], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") or []
    indices = parse_indices(specification, len(episodes))
    identities = {str(episodes[index]["identity_sha256"]) for index in indices}
    if len(identities) != len(indices):
        raise RuntimeError("duplicate selection identity")
    return payload, indices, identities


def decisions(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in (row.get("decision_trace") or []) if isinstance(item, dict)]


def detail(decision: dict[str, Any]) -> dict[str, Any]:
    value = decision.get("details")
    return value if isinstance(value, dict) else {}


def common_contract(row: dict[str, Any], expected_schedule: str) -> list[str]:
    failures: list[str] = []
    expected = {
        "policy": "nav3r_zplusm_mtu3d",
        "point_adapter_kind": "candidate_local_v182",
        "point_adapter_checkpoint_sha256": ADAPTER_SHA256,
        "shared_task_adapter_checkpoint_sha256": TASK_SHA256,
        "candidate_local_control_mode": "none",
        "zplusm_navigation_update_schedule": expected_schedule,
        "maximum_episode_steps": 500,
        "initial_scan_steps": 12,
        "initial_scan_uses_goal_category": False,
        "initial_scan_uses_goal_coordinates": False,
        "official_goal_coordinates_passed_to_policy": False,
    }
    for field, value in expected.items():
        if row.get(field) != value:
            failures.append(f"{field}={row.get(field)!r}, expected={value!r}")
    if not row.get("v182_runtime_acceptance"):
        failures.append("v182_runtime_acceptance missing")
    for index, decision in enumerate(decisions(row)):
        d = detail(decision)
        if d.get("nav3r_adapter_kind") != "candidate_local_v182":
            failures.append(f"decision[{index}] adapter kind drift")
        if d.get("shared_counterfactual_audit_v152") is None:
            failures.append(f"decision[{index}] shared counterfactual audit missing")
    return failures


def experiment_contract(row: dict[str, Any], experiment: str) -> list[str]:
    if experiment == "e1_no_v183":
        failures = common_contract(row, "defer_commit_until_translation")
        if row.get("v183_runtime_acceptance") is not None:
            failures.append("v183_runtime_acceptance must be null when disabled")
        for index, decision in enumerate(decisions(row)):
            if detail(decision).get("v183_active_class_safe_audit") is not None:
                failures.append(f"decision[{index}] still contains v183 arbitration")
        return failures
    if experiment == "e2_every_observation":
        failures = common_contract(row, "every_observation")
        if not row.get("v183_runtime_acceptance"):
            failures.append("v183_runtime_acceptance missing")
        for index, decision in enumerate(decisions(row)):
            if detail(decision).get("v183_active_class_safe_audit") is None:
                failures.append(f"decision[{index}] v183 arbitration missing")
        return failures
    raise ValueError(experiment)


def mechanism_stats(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    stats = {
        "episode_count": len(rows),
        "decision_count": 0,
        "point_branch_active_decisions": 0,
        "point_changed_decision_argmax": 0,
        "v183_audit_present_decisions": 0,
        "v183_accept_point_branch_decisions": 0,
        "v183_reject_point_branch_decisions": 0,
        "v183_point_class_change_decisions": 0,
        "navigation_action_count": 0,
        "update_request_count": 0,
        "state_advance_request_count": 0,
        "map_commit_count": 0,
        "rotation_only_commit_count": 0,
    }
    for row in rows.values():
        for decision in decisions(row):
            stats["decision_count"] += 1
            d = detail(decision)
            stats["point_branch_active_decisions"] += int(bool(d.get("nav3r_point_branch_active")))
            if d.get("nav3r_decision_argmax_equal") is False:
                stats["point_changed_decision_argmax"] += 1
            audit = d.get("v183_active_class_safe_audit")
            if isinstance(audit, dict):
                stats["v183_audit_present_decisions"] += 1
                accepted = bool(audit.get("accept_point_branch"))
                stats["v183_accept_point_branch_decisions"] += int(accepted)
                stats["v183_reject_point_branch_decisions"] += int(not accepted)
                stats["v183_point_class_change_decisions"] += int(
                    bool(audit.get("point_decision_prediction_changed"))
                )
        for action in row.get("action_trace") or []:
            if not isinstance(action, dict) or action.get("phase") != "navigation":
                continue
            stats["navigation_action_count"] += 1
            schedule = action.get("navigation_point_update_schedule") or {}
            if not isinstance(schedule, dict):
                continue
            requested = bool(schedule.get("request_update"))
            advanced = bool(schedule.get("advance_stream_state")) or bool(
                schedule.get("stream_state_advance_requested")
            )
            committed = bool(schedule.get("commit_point_map"))
            stats["update_request_count"] += int(requested)
            stats["state_advance_request_count"] += int(advanced)
            stats["map_commit_count"] += int(committed)
            preceding = str(schedule.get("preceding_action", "")).upper()
            displacement = float(schedule.get("preceding_displacement_m") or 0.0)
            rotation_only = preceding.startswith("TURN_") or displacement < 0.05
            stats["rotation_only_commit_count"] += int(committed and rotation_only)
    stats["point_branch_acceptance_rate_when_v183_present"] = (
        stats["v183_accept_point_branch_decisions"] / stats["v183_audit_present_decisions"]
        if stats["v183_audit_present_decisions"]
        else None
    )
    return stats


def write_csv(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["section", "group", "metric", "value"])
        for group, summary in payload["summaries"].items():
            for metric, value in summary.items():
                writer.writerow(["summary", group, metric, value])
        comparison = payload["comparison"]
        for metric, value in comparison["episode_weighted_benefit"].items():
            writer.writerow(["episode_weighted_benefit", "treatment_vs_control", metric, value])
        for metric, value in payload["mechanism"].items():
            writer.writerow(["mechanism", "treatment", metric, value])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("e1_no_v183", "e2_every_observation"), required=True)
    parser.add_argument("--treatment-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    args = parser.parse_args()

    selection, indices, expected_ids = selection_ids(args.selection, args.indices)
    treatment_raw, treatment_files = read_rows(args.treatment_root)
    control_all, control_files = read_rows(args.control_root)
    control_raw = {identity: control_all[identity] for identity in expected_ids}
    if set(treatment_raw) != expected_ids or set(control_raw) != expected_ids:
        raise RuntimeError("treatment/control identities do not match frozen selection indices")

    contract_failures: list[dict[str, Any]] = []
    for identity, row in treatment_raw.items():
        failures = experiment_contract(row, args.experiment)
        if failures:
            contract_failures.append({"identity_sha256": identity, "failures": failures})

    treatment = {identity: derive_row(row) for identity, row in treatment_raw.items()}
    control = {identity: derive_row(row) for identity, row in control_raw.items()}
    formula_audit = {
        "treatment": audit_archived_formulas(treatment_raw, treatment),
        "control": audit_archived_formulas(control_raw, control),
    }
    comparison = compare(
        treatment,
        control,
        seed=2026083121 if args.experiment == "e1_no_v183" else 2026083131,
        samples=args.bootstrap_samples,
    )
    gates = {
        "identity_exactness": set(treatment_raw) == set(control_raw) == expected_ids,
        "single_variable_contract": not contract_failures,
        "archived_metric_formulas_recompute": all(v["passed"] for v in formula_audit.values()),
        "adapter_sha_is_v182_seed123": all(
            row.get("point_adapter_checkpoint_sha256") == ADAPTER_SHA256
            for row in treatment_raw.values()
        ),
        "task_adapter_sha_is_frozen": all(
            row.get("shared_task_adapter_checkpoint_sha256") == TASK_SHA256
            for row in treatment_raw.values()
        ),
    }
    output = {
        "schema": f"nav3r-icra2027-v011-{args.experiment}-analysis/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "experiment": args.experiment,
        "gates": gates,
        "scope": {
            "selection_schema": selection.get("schema"),
            "selection_indices": indices,
            "episode_count": len(indices),
            "scene_count": len({row["scene_id"] for row in treatment.values()}),
            "bootstrap_samples": args.bootstrap_samples,
            "control": "immutable v187 correct",
        },
        "summaries": {
            "immutable_v187_correct": summarize(control),
            "treatment": summarize(treatment),
        },
        "comparison": comparison,
        "mechanism": mechanism_stats(treatment_raw),
        "control_mechanism": mechanism_stats(control_raw),
        "formula_audit": formula_audit,
        "contract_failures": contract_failures,
        "provenance": {
            "selection": {"path": str(args.selection), "sha256": sha256_file(args.selection)},
            "treatment_record_files": treatment_files,
            "control_record_files": control_files,
        },
        "result_acceptance": "all directions reported; passed means integrity, not performance superiority",
        "reported_metrics": list(SUMMARY_METRICS),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_csv, output)
    print(json.dumps({"status": output["status"], "gates": gates, "summaries": output["summaries"]}))


if __name__ == "__main__":
    main()
