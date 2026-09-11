#!/usr/bin/env python3
"""Audit the predeclared 60-episode HM3D-train reconstruction expansion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


POLICY = "reset_before_rotation_after_rejection"
MINIMUM_ACCEPTANCE = 0.90
MINIMUM_EPISODE_ACCEPTANCE = 0.75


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
    return records


def point_runtimes(records: Mapping[str, Mapping[str, Any]]):
    for record in records.values():
        for action in record["action_trace"]:
            for key in ("scan_update", "navigation_point_update"):
                update = action.get(key)
                if isinstance(update, Mapping):
                    runtime = update.get("zplusm_runtime")
                    if isinstance(runtime, Mapping):
                        yield runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quality = json.loads(
        (args.root / "zplusm_quality.json").read_text(encoding="utf-8")
    )
    diagnostic = json.loads(
        (args.root / "zplusm_rejection_diagnostic.json").read_text(
            encoding="utf-8"
        )
    )
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    records = read_records(args.root)
    expected = [
        str(row["identity_sha256"]) for row in selection["episodes"][:60]
    ]
    attempted = [
        runtime
        for runtime in point_runtimes(records)
        if runtime.get("zplusm_update_accepted") in {True, False}
    ]
    rotations = [
        runtime
        for runtime in attempted
        if float(runtime.get("reconstruction_input_translation_m", 1.0)) < 0.05
        and float(runtime.get("reconstruction_input_rotation_deg", 0.0)) >= 1.0
    ]
    nonrotations = [
        runtime
        for runtime in attempted
        if not (
            float(runtime.get("reconstruction_input_translation_m", 1.0)) < 0.05
            and float(runtime.get("reconstruction_input_rotation_deg", 0.0)) >= 1.0
        )
    ]
    rejected = [
        runtime
        for runtime in attempted
        if runtime.get("zplusm_update_accepted") is False
    ]
    episode_rates = [
        float(row["acceptance_rate"]) for row in diagnostic["episodes"]
    ]
    acceptance = float(diagnostic["combined"]["acceptance_rate"])
    gates = {
        "exact_first60_predeclared_train_identities": (
            sorted(records) == sorted(expected) and len(records) == 60
        ),
        "all_records_use_frozen_baseline_rollout": all(
            str(row["policy"]) == "mtu3d_baseline" for row in records.values()
        ),
        "all_records_use_selected_reconstruction_policy": all(
            str(row["zplusm_rejection_state_policy"]) == POLICY
            for row in records.values()
        ),
        "quality_analyzer_passed": quality.get("status") == "pass",
        "overall_acceptance_ge_0_90": acceptance >= MINIMUM_ACCEPTANCE,
        "minimum_episode_acceptance_ge_0_75": (
            min(episode_rates) >= MINIMUM_EPISODE_ACCEPTANCE
        ),
        "every_rotation_reset_before_reconstruction": bool(rotations)
        and all(
            runtime.get("stream_session_reset_before_update") is True
            for runtime in rotations
        ),
        "no_nonrotation_reset_before_reconstruction": all(
            runtime.get("stream_session_reset_before_update") is False
            for runtime in nonrotations
        ),
        "every_rejection_reset_after_reconstruction": bool(rejected)
        and all(
            runtime.get("stream_session_reset_after_rejection") is True
            for runtime in rejected
        ),
    }
    output = {
        "schema": "nav3r-zplusm-rotation-reset-expanded-train-audit/v48",
        "status": "pass" if all(gates.values()) else "fail",
        "official_hm3d_train_only": True,
        "navigation_labels_or_metrics_used_for_selection": False,
        "formal_validation_touched": False,
        "episode_count": len(records),
        "attempted_updates": int(diagnostic["combined"]["valid_update_attempts"]),
        "accepted_updates": int(diagnostic["combined"]["accepted"]),
        "acceptance_rate": acceptance,
        "minimum_episode_acceptance": min(episode_rates),
        "rotation_update_count": len(rotations),
        "nonrotation_update_count": len(nonrotations),
        "rejected_update_count": len(rejected),
        "gates": gates,
        "quality_gates": quality["gates"],
        "accepted_metrics": quality["accepted_metrics"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
