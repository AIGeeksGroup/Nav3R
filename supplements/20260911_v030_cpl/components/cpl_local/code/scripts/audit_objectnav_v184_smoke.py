#!/usr/bin/env python3
"""Architecture/runtime smoke audit for v184 before the formal panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    expected = {
        str(row["identity_sha256"]) for row in selection["episodes"][:2]
    }
    arms = {name: rows(args.root / name) for name in ("baseline", "correct", "coordinate")}
    if any(
        len(arm) != 2
        or {str(row["identity_sha256"]) for row in arm} != expected
        or any(row.get("status") != "complete" for row in arm)
        for arm in arms.values()
    ):
        raise RuntimeError("v184 smoke episode pairing/completion failed")
    shared_count = 0
    shared_zero_exact = 0
    correct_signal = 0
    coordinate_count = 0
    coordinate_strong = 0
    v183_count = 0
    v183_decision_exact = 0
    v183_accepted = 0
    for label in ("correct", "coordinate"):
        for row in arms[label]:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError("v184 smoke video missing")
            for decision in row.get("decision_trace") or []:
                details = decision.get("details") or {}
                v183 = details.get("v183_active_class_safe_audit") or {}
                if v183.get("schema") != "nav3r-v183-active-class-safe-early-fusion/v1":
                    raise RuntimeError("v183 smoke safety audit missing")
                v183_count += 1
                v183_decision_exact += int(
                    v183.get("decision_logits_exact_frozen_baseline") is True
                )
                v183_accepted += int(v183.get("accept_point_branch") is True)
                if label == "correct":
                    shared = details.get("shared_counterfactual_audit_v152") or {}
                    if shared.get("schema") != "nav3r-objectnav-shared-candidate-counterfactual-audit/v152":
                        raise RuntimeError("v184 shared counterfactual smoke audit missing")
                    shared_count += 1
                    shared_zero_exact += int(
                        shared.get("strict_zero_identity_passed") is True
                    )
                    correct_signal += int(
                        not bool(
                            (shared.get("correct_minus_baseline") or {}).get(
                                "all_task_logits_exact", True
                            )
                        )
                    )
                else:
                    control = details.get("pre_ptv3_coordinate_control") or {}
                    if control.get("schema") != "nav3r-pre-ptv3-coordinate-control/v156":
                        raise RuntimeError("v184 coordinate smoke audit missing")
                    coordinate_count += 1
                    coordinate_strong += int(
                        float(control.get("coordinate_changed_fraction", 0.0)) >= 0.99
                        and float(control.get("grid_coordinate_changed_fraction", 0.0)) >= 0.99
                        and control.get("input_feature_tensor_exact") is True
                        and control.get("ptv3_reencoded_after_intervention") is True
                    )
    checks = {
        "same_state_zero_exact_every_correct_decision": (
            shared_count > 0 and shared_zero_exact == shared_count
        ),
        "correct_point_signal_nonzero": correct_signal > 0,
        "coordinate_intervention_strong_every_decision": (
            coordinate_count > 0 and coordinate_strong == coordinate_count
        ),
        "v183_decision_exact_every_point_decision": (
            v183_count > 0 and v183_decision_exact == v183_count
        ),
        "v183_point_branch_accepted": v183_accepted > 0,
    }
    output = {
        "schema": "nav3r-objectnav-v184-smoke-audit/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "shared_counterfactual_decisions": shared_count,
        "strict_zero_decisions": shared_zero_exact,
        "correct_signal_nonzero_decisions": correct_signal,
        "coordinate_decisions": coordinate_count,
        "coordinate_strong_decisions": coordinate_strong,
        "v183_decisions": v183_count,
        "v183_point_accepted_decisions": v183_accepted,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if output["status"] != "passed":
        raise RuntimeError(f"v184 smoke failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
