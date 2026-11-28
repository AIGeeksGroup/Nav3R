#!/usr/bin/env python3
"""Audit and summarize the preregistered v182 two-scene chain pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = (
    "success_010m", "success_025m", "spl_010m", "spl_025m",
    "soft_spl", "final_dtg_m", "collision_per_action_rate",
)


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines() if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(float(row[name]) for row in rows) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--runtime-acceptance-recovery", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v182-two-scene-preregistration/v1":
        raise RuntimeError("unexpected v182 pilot preregistration schema")
    if prereg.get("created_before_objectnav_outcomes") is not True:
        raise RuntimeError("v182 pilot was not preregistered before outcomes")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v182 first pilot condition set drifted")
    expected = len(prereg.get("indices") or [])
    if expected != 2:
        raise RuntimeError("v182 chain pilot requires exactly two episodes")
    seed = int(prereg["selected_seed"])
    recovery = None
    if args.runtime_acceptance_recovery is not None:
        recovery = json.loads(
            args.runtime_acceptance_recovery.read_text(encoding="utf-8")
        )
        if not (
            recovery.get("schema")
            == "nav3r-v182-runtime-acceptance-recovery/v1"
            and recovery.get("created_after_outcomes") is True
            and recovery.get("metric_or_trajectory_fields_modified") is False
            and int(recovery.get("selected_seed", -1)) == seed
            and recovery.get("training_aggregate_sha256")
            == prereg.get("training_aggregate_sha256")
        ):
            raise RuntimeError("invalid v182 runtime-acceptance recovery sidecar")
    baseline_rows = read_rows(args.root / "baseline", expected)
    correct_rows = read_rows(args.root / f"seed{seed}_correct", expected)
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
        raise RuntimeError("v182 baseline/correct episode pairing failed")

    active_decisions = 0
    quality_audited_decisions = 0
    mean_abs_gates: list[float] = []
    for row in correct_rows:
        if row.get("point_adapter_kind") != "candidate_local_v182":
            raise RuntimeError("v182 adapter kind drifted")
        acceptance = row.get("v182_runtime_acceptance") or {}
        if not acceptance and recovery is not None:
            training_report = row.get("point_adapter_training_report") or {}
            if not (
                row.get("point_adapter_checkpoint_sha256")
                == recovery.get("adapter_checkpoint_sha256")
                and training_report.get("sha256")
                == recovery.get("training_report_sha256")
            ):
                raise RuntimeError("v182 recovery provenance does not match row")
            acceptance = recovery.get("runtime_acceptance") or {}
        if not (
            acceptance.get("paired_objectnav_baseline_correct_eligible") is True
            and acceptance.get("single_insertion_after_layer3_before_layer4") is True
            and acceptance.get("ptv3_zero_exact_frozen_baseline") is True
            and acceptance.get("post_logit_residual_absent") is True
            and int(acceptance.get("seed", -1)) == seed
        ):
            raise RuntimeError("v182 runtime acceptance is missing")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            active_decisions += 1
            audit = details.get("v182_layer34_quality_gate_audit") or {}
            gate = audit.get("gate_audit") or {}
            if not (
                audit.get("schema")
                == "nav3r-mtu3d-ptv3-layer34-quality-gate-adapter/v182"
                and audit.get("human_insertion_after_layer") == 3
                and audit.get("human_insertion_before_layer") == 4
                and audit.get("insertion_count_per_forward") == 1
                and gate.get("gate_mode") == "public"
                and int(gate.get("active_candidate_count", 0)) > 0
                and int(gate.get("nonzero_candidate_count", 0)) > 0
                and float(gate.get("max_abs_public_delta", 0.0)) > 0.0
            ):
                raise RuntimeError("v182 live layer3->4 quality audit failed")
            value = float(gate.get("mean_abs_gate", float("nan")))
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise RuntimeError("v182 mean absolute quality gate is invalid")
            mean_abs_gates.append(value)
            quality_audited_decisions += 1
    if active_decisions < 1 or quality_audited_decisions != active_decisions:
        raise RuntimeError("v182 quality-gated point branch was not audited live")

    delta = {
        name: mean(
            float(correct[identity][name]) - float(baseline[identity][name])
            for identity in baseline
        )
        for name in METRICS
    }
    positive = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    output = {
        "schema": "nav3r-objectnav-v182-two-scene-analysis/v1",
        "status": "passed",
        "role": "chain_and_direction_pilot_not_final_efficacy_evidence",
        "selected_seed": seed,
        "episode_count": expected,
        "video_count": len(baseline_rows) + len(correct_rows),
        "active_point_decision_count": active_decisions,
        "quality_audited_decision_count": quality_audited_decisions,
        "mean_abs_candidate_quality_gate": mean(mean_abs_gates),
        "baseline": summarize(baseline_rows),
        "correct": summarize(correct_rows),
        "correct_minus_baseline": delta,
        "expand_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
        },
        "controls_deferred_until_positive_correct_cloud_result": True,
        "runtime_acceptance_recovered_from_sidecar": recovery is not None,
        "runtime_acceptance_recovery_sha256": (
            hashlib.sha256(args.runtime_acceptance_recovery.read_bytes()).hexdigest()
            if args.runtime_acceptance_recovery is not None else None
        ),
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
