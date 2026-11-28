#!/usr/bin/env python3
"""Paired baseline/correct analysis for the preregistered v171 fresh-66 panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = {
    "success_010m": True,
    "success_025m": True,
    "spl_010m": True,
    "spl_025m": True,
    "soft_spl": True,
    "final_dtg_m": False,
    "collision_per_action_rate": False,
}


def records_under(path: Path, expected: int) -> list[dict[str, Any]]:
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


def value(row: dict[str, Any], name: str) -> float:
    if name == "collision_per_action_rate":
        result = float(row["collisions"]) / max(int(row["steps"]), 1)
    else:
        result = float(row[name])
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite {name}")
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(value(row, name) for row in rows) for name in METRICS}


def bootstrap(
    pairs: list[dict[str, Any]], metric: str, larger_is_better: bool
) -> dict[str, Any]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        raw = pair["correct"][metric] - pair["baseline"][metric]
        by_scene[pair["scene_id"]].append(raw if larger_is_better else -raw)
    scenes = sorted(by_scene)
    scene_values = np.asarray(
        [mean(by_scene[scene]) for scene in scenes], dtype=np.float64
    )
    rng = np.random.default_rng(2026082105)
    indices = rng.integers(0, len(scene_values), size=(100_000, len(scene_values)))
    distribution = scene_values[indices].mean(axis=1)
    positive = sum(
        (pair["correct"][metric] - pair["baseline"][metric])
        * (1.0 if larger_is_better else -1.0)
        > 1.0e-12
        for pair in pairs
    )
    negative = sum(
        (pair["correct"][metric] - pair["baseline"][metric])
        * (1.0 if larger_is_better else -1.0)
        < -1.0e-12
        for pair in pairs
    )
    return {
        "larger_is_better": larger_is_better,
        "benefit_episode_micro": float(
            mean(
                (pair["correct"][metric] - pair["baseline"][metric])
                * (1.0 if larger_is_better else -1.0)
                for pair in pairs
            )
        ),
        "benefit_scene_macro": float(scene_values.mean()),
        "scene_cluster_bootstrap_ci95": [
            float(np.quantile(distribution, 0.025)),
            float(np.quantile(distribution, 0.975)),
        ],
        "episode_direction": {
            "positive": positive,
            "ties": len(pairs) - positive - negative,
            "negative": negative,
        },
        "scene_count": len(scenes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if prereg.get("schema") != "nav3r-objectnav-v171-fresh66-preregistration/v1":
        raise RuntimeError("unexpected v171 fresh66 preregistration")
    if prereg.get("created_before_navigation_outcomes") is not True:
        raise RuntimeError("fresh66 was not preregistered")
    if prereg.get("conditions") != ["baseline", "correct"]:
        raise RuntimeError("condition drift")
    expected = int(prereg["episode_count"])
    if expected != 66 or int(prereg["scene_count"]) != 24:
        raise RuntimeError("fresh66 panel size drift")
    if selection.get("selection_sha256") != prereg.get("selection_internal_sha256"):
        raise RuntimeError("selection drift")
    seed = int(prereg["selected_seed"])
    arms = {
        "baseline": records_under(args.root / "baseline", expected),
        "correct": records_under(args.root / f"seed{seed}_correct", expected),
    }
    indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for label, rows in arms.items():
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        indexed[label] = {str(row["identity_sha256"]): row for row in rows}
        if len(indexed[label]) != expected:
            raise RuntimeError(f"{label}: duplicate identity")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")
    if set(indexed["baseline"]) != set(indexed["correct"]):
        raise RuntimeError("baseline/correct identity mismatch")
    if len({row["scene_id"] for row in arms["baseline"]}) != 24:
        raise RuntimeError("fresh66 scene count drift")

    active = exact = zplusm_seen = zplusm_accepted = 0
    depth_p90: list[float] = []
    for row in arms["correct"]:
        if row.get("point_adapter_kind") != "candidate_local_v171":
            raise RuntimeError("v171 adapter kind drift")
        acceptance = row.get("v171_runtime_acceptance") or {}
        if not (
            acceptance.get("paired_objectnav_baseline_correct_eligible") is True
            and acceptance.get("decision_logits_exact_frozen_baseline") is True
            and int(acceptance.get("seed", -1)) == seed
        ):
            raise RuntimeError("v171 runtime acceptance missing")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            active += 1
            exact += int(float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0)
            audit = details.get("v171_early_token_ground_audit") or {}
            if not (
                audit.get("schema")
                == "nav3r-mtu3d-ptv3-early-token-ground-adapter/v171"
                and audit.get("decision_logits_exact_baseline") is True
                and audit.get("point_branch_scope") == "ground_candidate_ranking_only"
                and set(audit.get("last_forward") or {}) == {"0", "1", "2"}
            ):
                raise RuntimeError("v171 live early-token audit failed")
            runtime = decision.get("zplusm_runtime") or {}
            if runtime:
                zplusm_seen += 1
                zplusm_accepted += int(runtime.get("zplusm_update_accepted") is True)
                if runtime.get("metric_depth_error_p90_m") is not None:
                    depth_p90.append(float(runtime["metric_depth_error_p90_m"]))
    if active < 1 or exact != active:
        raise RuntimeError("v171 point activation/decision exactness failed")

    pairs = []
    for identity in sorted(indexed["baseline"]):
        base = indexed["baseline"][identity]
        correct = indexed["correct"][identity]
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": base["scene_id"],
                "episode_id": base["episode_id"],
                "object_category": base["object_category"],
                "baseline": {name: value(base, name) for name in METRICS},
                "correct": {name: value(correct, name) for name in METRICS},
            }
        )
    summaries = {label: summarize(rows) for label, rows in arms.items()}
    deltas = {
        name: summaries["correct"][name] - summaries["baseline"][name]
        for name in METRICS
    }
    paired = {
        name: bootstrap(pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    positive = bool(
        deltas["success_025m"] > 0.0
        or deltas["spl_025m"] > 0.0
        or (deltas["soft_spl"] > 0.0 and deltas["final_dtg_m"] < 0.0)
    )
    output = {
        "schema": "nav3r-objectnav-v171-fresh66-analysis/v1",
        "status": "passed",
        "role": "fresh_scene_disjoint_stability_evidence",
        "selected_seed": seed,
        "episode_count": expected,
        "scene_count": 24,
        "video_count": 132,
        "active_point_decision_count": active,
        "decision_exact_baseline_count": exact,
        "zplusm_runtime_observation_count": zplusm_seen,
        "zplusm_update_acceptance_rate": (
            zplusm_accepted / zplusm_seen if zplusm_seen else None
        ),
        "zplusm_depth_error_p90_max_m": max(depth_p90) if depth_p90 else None,
        "baseline": summaries["baseline"],
        "correct": summaries["correct"],
        "correct_minus_baseline": deltas,
        "paired_scene_cluster_bootstrap_report_only": paired,
        "positive_small_gain_gate": {
            "definition": (
                "positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL "
                "and lower final DTG"
            ),
            "passed": positive,
            "bootstrap_ci_is_reported_not_a_hard_gate": True,
        },
        "pairs": pairs,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
