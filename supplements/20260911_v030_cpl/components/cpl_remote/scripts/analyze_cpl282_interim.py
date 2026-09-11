#!/usr/bin/env python3
"""Analyze the preregistered all-36-scene interim ObjectNav comparison."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = (
    "success_010m", "spl_010m", "success_025m", "spl_025m", "soft_spl",
    "final_dtg_m", "collision_per_action_rate", "path_length_m", "steps",
)
LOWER_IS_BETTER = {"final_dtg_m", "collision_per_action_rate", "path_length_m", "steps"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row.get("identity_sha256", ""))
            if not identity or identity in rows:
                raise RuntimeError(f"invalid/duplicate identity in {path}:{line_number}: {identity}")
            rows[identity] = row
    if not rows:
        raise RuntimeError(f"no records under {root}")
    return rows


def exact(rows: dict[str, Any], expected: set[str], label: str) -> None:
    if set(rows) != expected:
        raise RuntimeError(
            f"{label} identity mismatch: missing={len(expected-set(rows))}, extra={len(set(rows)-expected)}"
        )


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {metric: mean(float(row[metric]) for row in rows.values()) for metric in METRICS}


def benefit(treatment: float, control: float, metric: str) -> float:
    delta = treatment - control
    return -delta if metric in LOWER_IS_BETTER else delta


def compare(
    treatment: dict[str, dict[str, Any]],
    control: dict[str, dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    t_summary, c_summary = summarize(treatment), summarize(control)
    by_scene: dict[str, dict[str, list[float]]] = {
        metric: defaultdict(list) for metric in METRICS
    }
    directions = {metric: {"positive": 0, "negative": 0, "ties": 0} for metric in METRICS}
    for identity, row in treatment.items():
        for metric in METRICS:
            value = benefit(float(row[metric]), float(control[identity][metric]), metric)
            by_scene[metric][str(row["scene_id"])].append(value)
            key = "positive" if value > 1.0e-12 else "negative" if value < -1.0e-12 else "ties"
            directions[metric][key] += 1
    cis: dict[str, list[float]] = {}
    for metric_index, metric in enumerate(METRICS):
        values = np.asarray(
            [mean(v) for _, v in sorted(by_scene[metric].items())], dtype=np.float64
        )
        rng = np.random.default_rng(seed + metric_index)
        choices = rng.integers(0, len(values), size=(100_000, len(values)))
        cis[metric] = [float(x) for x in np.quantile(values[choices].mean(axis=1), [0.025, 0.975])]
    return {
        "benefit_point_estimate": {
            metric: benefit(t_summary[metric], c_summary[metric], metric) for metric in METRICS
        },
        "scene_cluster_bootstrap_ci95": cis,
        "episode_direction": directions,
    }


def merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    overlap = set(left).intersection(right)
    if overlap:
        raise RuntimeError(f"merge overlap: {len(overlap)}")
    return {**left, **right}


def audit(path: Path, count: int, *, video: bool) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    key = "video_count" if video else "episode_count"
    passed = payload.get("status") == "passed" and int(payload.get(key, -1)) == count
    return {"path": str(path), "sha256": sha256_file(path), key: payload.get(key), "passed": passed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interim-root", type=Path, required=True)
    parser.add_argument("--interim-selection", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    interim_selection = json.loads(args.interim_selection.read_text(encoding="utf-8"))
    prior_selection = json.loads(args.prior_selection.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    if not (
        interim_selection.get("schema") == "nav3r-hm3d-objectnav-selection/v191-cpl-interim216-val36"
        and int(interim_selection.get("episode_count", -1)) == 216
        and int(interim_selection.get("unique_scene_count", -1)) == 36
        and interim_selection.get("model_outcome_metrics_read_or_used") is False
        and prior_selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-cpl-val36-balanced66"
        and int(prior_selection.get("episode_count", -1)) == 66
        and amendment.get("amendment_id") == "r12-interim216-all36-scenes"
    ):
        raise RuntimeError("interim preregistration contract mismatch")

    interim_ids = {str(row["identity_sha256"]) for row in interim_selection["episodes"]}
    prior_ids = {str(row["identity_sha256"]) for row in prior_selection["episodes"]}
    if interim_ids & prior_ids or len(interim_ids | prior_ids) != 282:
        raise RuntimeError("interim/prior identity partition invalid")

    labels = ("baseline", "correct")
    interim = {label: read_rows(args.interim_root / label) for label in labels}
    prior = {label: read_rows(args.prior_root / label) for label in labels}
    for label in labels:
        exact(interim[label], interim_ids, f"interim216/{label}")
        exact(prior[label], prior_ids, f"prior66/{label}")
    combined = {label: merge(prior[label], interim[label]) for label in labels}

    audits = {
        scope: {
            label: {
                "chain": audit(root / f"{label}_chain_audit.json", count, video=False),
                "video": audit(root / f"{label}_video_audit.json", count, video=True),
            }
            for label in labels
        }
        for scope, root, count in (
            ("prior66", args.prior_root, 66),
            ("interim216", args.interim_root, 216),
        )
    }
    integrity = all(
        item[kind]["passed"]
        for scope in audits.values()
        for item in scope.values()
        for kind in ("chain", "video")
    )
    interim_comparison = compare(interim["correct"], interim["baseline"], seed=2026090201)
    combined_comparison = compare(combined["correct"], combined["baseline"], seed=2026090221)
    output = {
        "schema": "nav3r-objectnav-cpl-interim282-analysis/v1",
        "status": "passed" if integrity else "failed",
        "interpretation": "preregistered interim evidence; full983 remains the final confirmatory population",
        "integrity_gates": {"all_chain_and_video_audits_passed": integrity},
        "effect_checks_report_only": {
            "interim216_correct_above_baseline_sr025_and_spl025": all(
                interim_comparison["benefit_point_estimate"][m] > 0 for m in ("success_025m", "spl_025m")
            ),
            "combined282_correct_above_baseline_sr025_and_spl025": all(
                combined_comparison["benefit_point_estimate"][m] > 0 for m in ("success_025m", "spl_025m")
            ),
        },
        "scope": {
            "new_episode_count": 216,
            "reused_preregistered_episode_count": 66,
            "combined_episode_count": 282,
            "scene_count": 36,
            "paired_arms": list(labels),
        },
        "interim216": {
            "summaries": {label: summarize(rows) for label, rows in interim.items()},
            "correct_vs_baseline": interim_comparison,
        },
        "combined282": {
            "summaries": {label: summarize(rows) for label, rows in combined.items()},
            "correct_vs_baseline": combined_comparison,
        },
        "audits": audits,
        "input_sha256": {
            "interim_selection": sha256_file(args.interim_selection),
            "prior_selection": sha256_file(args.prior_selection),
            "amendment": sha256_file(args.amendment),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "effect_checks": output["effect_checks_report_only"]}, sort_keys=True))


if __name__ == "__main__":
    main()
