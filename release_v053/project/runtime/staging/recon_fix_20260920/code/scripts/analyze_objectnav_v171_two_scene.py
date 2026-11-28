#!/usr/bin/env python3
"""Analyze the preregistered selected-seed v171 ObjectNav pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = (
    "success_010m", "success_025m", "spl_010m", "spl_025m",
    "soft_spl", "final_dtg_m", "collision_per_action_rate",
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


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(float(row[name]) for row in rows) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v171-two-scene-preregistration/v1":
        raise RuntimeError("unexpected v171 pilot preregistration schema")
    if prereg.get("created_before_objectnav_outcomes") is not True:
        raise RuntimeError("v171 pilot was not preregistered before outcomes")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("v171 first pilot condition set drifted")
    expected = len(prereg.get("indices") or [])
    if expected != 2:
        raise RuntimeError("v171 first pilot requires exactly two episodes")
    seed = int(prereg["selected_seed"])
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
        raise RuntimeError("v171 baseline/correct episode pairing failed")
    active = 0
    for row in correct_rows:
        if row.get("point_adapter_kind") != "candidate_local_v171":
            raise RuntimeError("v171 adapter kind drifted")
        acceptance = row.get("v171_runtime_acceptance") or {}
        if not (
            acceptance.get("paired_objectnav_baseline_correct_eligible") is True
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and int(acceptance.get("seed", -1)) == seed
        ):
            raise RuntimeError("v171 runtime acceptance is missing")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            audit = details.get("v171_early_token_ground_audit") or {}
            if not (
                audit.get("schema")
                == "nav3r-mtu3d-ptv3-early-token-ground-adapter/v171"
                and audit.get("point_branch_scope") == "ground_candidate_ranking_only"
                and audit.get("decision_logits_exact_baseline") is True
                and set(audit.get("last_forward") or {}) == {"0", "1", "2"}
            ):
                raise RuntimeError("v171 live early-token audit failed")
            active += 1
    if active < 1:
        raise RuntimeError("v171 point branch was never active")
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
        "schema": "nav3r-objectnav-v171-two-scene-analysis/v1",
        "status": "passed",
        "role": "chain_and_direction_pilot_not_final_efficacy_evidence",
        "selected_seed": seed,
        "episode_count": expected,
        "video_count": len(baseline_rows) + len(correct_rows),
        "active_point_decision_count": active,
        "baseline": summarize(baseline_rows),
        "correct": summarize(correct_rows),
        "correct_minus_baseline": delta,
        "expand_to_twelve_episode_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
        },
        "controls_deferred_until_positive_correct_cloud_result": True,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
