#!/usr/bin/env python3
"""Transparent post-hoc meta-analysis of two disjoint locked ObjectNav panels."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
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
BOOTSTRAP_SEED = 2026082304
BOOTSTRAP_SAMPLES = 100_000


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_pairs(rows: list[dict[str, Any]], panel: str) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        result.append(
            {
                "panel": panel,
                "identity_sha256": str(row["identity_sha256"]),
                "scene_id": str(row["scene_id"]),
                "object_category": str(row.get("object_category", "")),
                "baseline": {name: float(row["baseline"][name]) for name in METRICS},
                "correct": {name: float(row["correct"][name]) for name in METRICS},
            }
        )
    return result


def summarize(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    larger = METRICS[metric]
    direction = 1.0 if larger else -1.0
    raw_delta = [row["correct"][metric] - row["baseline"][metric] for row in rows]
    benefit = [direction * value for value in raw_delta]
    by_scene: dict[str, list[float]] = defaultdict(list)
    by_panel_scene: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_panel: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, benefit):
        by_scene[row["scene_id"]].append(value)
        by_panel_scene[row["panel"]][row["scene_id"]].append(value)
        by_panel[row["panel"]].append(value)
    scene_values = np.asarray(
        [mean(by_scene[scene]) for scene in sorted(by_scene)], dtype=np.float64
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(
        0, len(scene_values), size=(BOOTSTRAP_SAMPLES, len(scene_values))
    )
    pooled_distribution = scene_values[indices].mean(axis=1)

    # Preserve the two panel identities and resample scenes independently inside
    # each panel.  This is descriptive because the aggregation was specified
    # after v184 outcomes; it is not retroactively preregistered evidence.
    panel_distributions = []
    for panel in sorted(by_panel_scene):
        panel_values = np.asarray(
            [
                mean(by_panel_scene[panel][scene])
                for scene in sorted(by_panel_scene[panel])
            ],
            dtype=np.float64,
        )
        panel_indices = rng.integers(
            0,
            len(panel_values),
            size=(BOOTSTRAP_SAMPLES, len(panel_values)),
        )
        panel_distributions.append(panel_values[panel_indices].mean(axis=1))
    stratified_distribution = np.stack(panel_distributions, axis=0).mean(axis=0)
    eps = 1.0e-12
    return {
        "larger_is_better": larger,
        "raw_correct_minus_baseline_episode_micro": mean(raw_delta),
        "benefit_episode_micro": mean(benefit),
        "benefit_scene_macro": float(scene_values.mean()),
        "pooled_scene_cluster_ci95": np.quantile(
            pooled_distribution, [0.025, 0.975]
        ).tolist(),
        "panel_stratified_scene_bootstrap_ci95": np.quantile(
            stratified_distribution, [0.025, 0.975]
        ).tolist(),
        "episode_direction": {
            "positive": sum(value > eps for value in benefit),
            "ties": sum(abs(value) <= eps for value in benefit),
            "negative": sum(value < -eps for value in benefit),
        },
        "per_panel_benefit_episode_micro": {
            panel: mean(values) for panel, values in sorted(by_panel.items())
        },
        "scene_count": len(by_scene),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v183-main", type=Path, required=True)
    parser.add_argument("--v183-controls", type=Path, required=True)
    parser.add_argument("--v184", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v183_main = load(args.v183_main)
    v183_controls = load(args.v183_controls)
    v184 = load(args.v184)
    if not (
        v183_main.get("schema")
        == "nav3r-objectnav-v183-identity-fresh66-analysis/v1"
        and v183_controls.get("schema")
        == "nav3r-objectnav-v183-ptv3zero-mismatch-diagnostic/v1"
        and v184.get("schema")
        == "nav3r-objectnav-v184-confirmatory66-analysis/v1"
    ):
        raise RuntimeError("unexpected source analysis schema")
    main_pairs = normalize_pairs(v183_main["pairs"], "v183") + normalize_pairs(
        v184["pairs"]["correct_vs_baseline"], "v184"
    )
    coordinate_pairs = normalize_pairs(
        v183_controls["correct_vs_coordinate_pairs"], "v183"
    ) + normalize_pairs(v184["pairs"]["correct_vs_coordinate"], "v184")
    for label, rows in (("main", main_pairs), ("coordinate", coordinate_pairs)):
        identities = [row["identity_sha256"] for row in rows]
        if len(rows) != 132 or len(set(identities)) != 132:
            raise RuntimeError(f"{label}: panels are not 132 disjoint identities")
        if {row["panel"] for row in rows} != {"v183", "v184"}:
            raise RuntimeError(f"{label}: panel identity drift")
    output = {
        "schema": "nav3r-objectnav-v183-v184-disjoint-panel-meta-analysis/v1",
        "status": "descriptive_posthoc_not_preregistered",
        "panel_count": 2,
        "episode_count_per_comparison": 132,
        "episode_identity_sets_disjoint": True,
        "scene_count": len({row["scene_id"] for row in main_pairs}),
        "panel_roles": {
            "v183": "first identity-fresh developmental panel",
            "v184": "second identity-fresh preregistered confirmatory panel",
        },
        "source_gate_status": {
            "v183_main_positive_small_gain": bool(
                v183_main["positive_small_gain_gate"]["passed"]
            ),
            "v183_full_control_panel_passed": bool(
                v183_controls["preregistered_control_panel_passed"]
            ),
            "v184_status": str(v184["status"]),
            "v184_failed_gates": list(v184["failed_gates"]),
        },
        "correct_vs_baseline": {
            metric: summarize(main_pairs, metric) for metric in METRICS
        },
        "correct_vs_coordinate": {
            metric: summarize(coordinate_pairs, metric) for metric in METRICS
        },
        "interpretation": (
            "The two panels were selected without navigation metrics and have disjoint "
            "episode identities. This combined analysis was specified after v184 outcomes, "
            "so its confidence intervals are descriptive and cannot replace either source "
            "panel's preregistered gate status."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
