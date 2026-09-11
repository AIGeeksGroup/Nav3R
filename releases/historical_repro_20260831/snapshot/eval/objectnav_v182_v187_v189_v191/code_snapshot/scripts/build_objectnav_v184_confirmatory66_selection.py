#!/usr/bin/env python3
"""Build a second deterministic identity-fresh ObjectNav v184 panel."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


CATEGORIES = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
PER_CATEGORY = 11
PANEL_SIZE = len(CATEGORIES) * PER_CATEGORY
CONTROL_SEED = 2026082303
MAXIMUM_PER_SCENE = 5
EPISODE_FIELDS = (
    "identity_sha256",
    "scene_id",
    "episode_index",
    "episode_id",
    "object_category",
    "content_path",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_key(identity: str) -> str:
    return hashlib.sha256(f"{CONTROL_SEED}|{identity}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-selection", type=Path, required=True)
    parser.add_argument("--historical-exclusion", type=Path, required=True)
    parser.add_argument("--previous-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source_selection.read_text(encoding="utf-8"))
    historical = json.loads(args.historical_exclusion.read_text(encoding="utf-8"))
    previous = json.loads(args.previous_selection.read_text(encoding="utf-8"))
    if not (
        source.get("schema")
        == "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout"
        and source.get("split") == "val"
        and len(source.get("episodes") or []) == 386
        and historical.get("schema")
        == "nav3r-objectnav-historical-identity-exclusion/v64"
        and historical.get("navigation_metrics_read_or_used") is False
        and previous.get("schema")
        == "nav3r-hm3d-objectnav-selection/v183-identity-fresh66"
        and previous.get("navigation_metrics_read_or_used") is False
        and previous.get("navigation_metric_fields_copied_to_output") is False
    ):
        raise RuntimeError("v184 source/exclusion protocol drifted")

    historically_excluded = {
        str(row["identity_sha256"]) for row in historical["episodes"]
    }
    previously_used = {str(row["identity_sha256"]) for row in previous["episodes"]}
    excluded = historically_excluded | previously_used
    if historically_excluded & previously_used:
        raise RuntimeError("v183 selection unexpectedly overlaps historical identities")
    candidates = [
        {
            **{name: row[name] for name in EPISODE_FIELDS},
            "source_selection_index": index,
        }
        for index, row in enumerate(source["episodes"])
        if str(row["identity_sha256"]) not in excluded
    ]
    by_category = {
        category: [
            row for row in candidates if str(row["object_category"]) == category
        ]
        for category in CATEGORIES
    }
    if any(len(rows) < PER_CATEGORY for rows in by_category.values()):
        raise RuntimeError("not enough untouched identities per category")

    # Solve the category quotas and scene cap globally.  The earlier round-robin
    # greedy can stall even when a feasible panel exists because the six target
    # categories have different scene support.  The objective depends only on
    # the predeclared identity hash; no navigation metric is loaded.
    scenes = sorted({str(row["scene_id"]) for row in candidates})
    constraints: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    for category in CATEGORIES:
        constraints.append(
            np.asarray(
                [float(str(row["object_category"]) == category) for row in candidates],
                dtype=np.float64,
            )
        )
        lower.append(float(PER_CATEGORY))
        upper.append(float(PER_CATEGORY))
    for scene in scenes:
        constraints.append(
            np.asarray(
                [float(str(row["scene_id"]) == scene) for row in candidates],
                dtype=np.float64,
            )
        )
        lower.append(0.0)
        upper.append(float(MAXIMUM_PER_SCENE))
    objective = np.asarray(
        [
            int(stable_key(str(row["identity_sha256"]))[:16], 16) / float(2**64)
            + index * 1.0e-12
            for index, row in enumerate(candidates)
        ],
        dtype=np.float64,
    )
    solution = milp(
        c=objective,
        integrality=np.ones(len(candidates), dtype=np.int32),
        bounds=Bounds(np.zeros(len(candidates)), np.ones(len(candidates))),
        constraints=LinearConstraint(
            np.stack(constraints, axis=0),
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
        ),
        options={"presolve": True},
    )
    if not solution.success or solution.x is None:
        raise RuntimeError(f"v184 global allocation infeasible: {solution.message}")
    selected = [
        row for row, value in zip(candidates, solution.x) if float(value) >= 0.5
    ]
    selected_ids = {str(row["identity_sha256"]) for row in selected}
    category_count = Counter(str(row["object_category"]) for row in selected)
    scene_count = Counter(str(row["scene_id"]) for row in selected)

    if category_count != Counter({category: PER_CATEGORY for category in CATEGORIES}):
        raise RuntimeError("v184 category allocation drifted")
    if max(scene_count.values()) > MAXIMUM_PER_SCENE:
        raise RuntimeError("v184 scene cap drifted")
    if selected_ids & excluded or len(selected_ids) != PANEL_SIZE:
        raise RuntimeError("v184 fresh identity contract failed")
    selected.sort(key=lambda row: int(row["source_selection_index"]))
    selection_core = {
        "schema": "nav3r-hm3d-objectnav-selection/v184-confirmatory66",
        "dataset": source.get("dataset"),
        "split": "val",
        "seed": CONTROL_SEED,
        "episode_count": PANEL_SIZE,
        "selection_mode": (
            "exclude_all_historical_and_v183_identities_then_category_balanced_"
            "scene_load_greedy_without_navigation_metrics"
        ),
        "category_counts": dict(sorted(category_count.items())),
        "unique_scene_count": len(scene_count),
        "maximum_episodes_per_scene": MAXIMUM_PER_SCENE,
        "scene_episode_counts": dict(sorted(scene_count.items())),
        "freshness_scope": "episode_identity_only_not_scene_pristine",
        "all_validation_scenes_historically_touched": True,
        "navigation_metrics_read_or_used": False,
        "navigation_metric_fields_copied_to_output": False,
        "uses_goal_coordinates_for_policy": False,
        "source_selection_sha256": sha256_file(args.source_selection),
        "historical_exclusion_sha256": sha256_file(args.historical_exclusion),
        "previous_v183_selection_sha256": sha256_file(args.previous_selection),
        "historically_touched_identity_count": len(historically_excluded),
        "previous_v183_identity_count": len(previously_used),
        "total_excluded_identity_count": len(excluded),
        "remaining_identity_count_before_selection": len(candidates),
        "allocation_solver": {
            "name": "scipy.optimize.milp",
            "success": bool(solution.success),
            "status": int(solution.status),
            "message": str(solution.message),
            "objective_uses_navigation_metrics": False,
        },
        "episodes": selected,
    }
    canonical = json.dumps(
        selection_core, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    selection_core["selection_sha256"] = hashlib.sha256(canonical).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(selection_core, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "episodes": PANEL_SIZE,
                "scenes": len(scene_count),
                "categories": dict(sorted(category_count.items())),
                "selection_sha256": selection_core["selection_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
