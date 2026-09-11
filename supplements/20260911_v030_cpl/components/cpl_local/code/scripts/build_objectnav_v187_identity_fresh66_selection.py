#!/usr/bin/env python3
"""Build a third metric-blind, episode-identity-disjoint ObjectNav panel."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


CATEGORIES = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
PER_CATEGORY = 11
PANEL_SIZE = 66
CONTROL_SEED = 2026082307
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


def identities(payload: dict) -> set[str]:
    return {str(row["identity_sha256"]) for row in payload.get("episodes") or []}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-selection", type=Path, required=True)
    parser.add_argument("--historical-exclusion", type=Path, required=True)
    parser.add_argument("--v183-selection", type=Path, required=True)
    parser.add_argument("--v184-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source_selection.read_text(encoding="utf-8"))
    historical = json.loads(args.historical_exclusion.read_text(encoding="utf-8"))
    v183 = json.loads(args.v183_selection.read_text(encoding="utf-8"))
    v184 = json.loads(args.v184_selection.read_text(encoding="utf-8"))
    if not (
        source.get("schema") == "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout"
        and source.get("split") == "val"
        and len(source.get("episodes") or []) == 386
        and historical.get("schema")
        == "nav3r-objectnav-historical-identity-exclusion/v64"
        and historical.get("navigation_metrics_read_or_used") is False
        and v183.get("schema")
        == "nav3r-hm3d-objectnav-selection/v183-identity-fresh66"
        and v184.get("schema")
        == "nav3r-hm3d-objectnav-selection/v184-confirmatory66"
        and v183.get("navigation_metrics_read_or_used") is False
        and v184.get("navigation_metrics_read_or_used") is False
    ):
        raise RuntimeError("v187 source/exclusion protocol drifted")

    historical_ids = identities(historical)
    v183_ids = identities(v183)
    v184_ids = identities(v184)
    if historical_ids & v183_ids or historical_ids & v184_ids or v183_ids & v184_ids:
        raise RuntimeError("input exclusion sets unexpectedly overlap")
    excluded = historical_ids | v183_ids | v184_ids
    candidates = [
        {
            **{field: row[field] for field in EPISODE_FIELDS},
            "source_selection_index": index,
        }
        for index, row in enumerate(source["episodes"])
        if str(row["identity_sha256"]) not in excluded
    ]
    remaining_by_category = Counter(str(row["object_category"]) for row in candidates)
    if any(remaining_by_category[category] < PER_CATEGORY for category in CATEGORIES):
        raise RuntimeError(
            f"not enough identity-fresh candidates per category: {remaining_by_category}"
        )

    scenes = sorted({str(row["scene_id"]) for row in candidates})
    constraint_rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    for category in CATEGORIES:
        constraint_rows.append(
            np.asarray(
                [float(str(row["object_category"]) == category) for row in candidates],
                dtype=np.float64,
            )
        )
        lower.append(float(PER_CATEGORY))
        upper.append(float(PER_CATEGORY))
    for scene in scenes:
        constraint_rows.append(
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
            np.stack(constraint_rows),
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
        ),
        options={"presolve": True},
    )
    if not solution.success or solution.x is None:
        raise RuntimeError(f"v187 global allocation infeasible: {solution.message}")
    selected = [
        row for row, value in zip(candidates, solution.x) if float(value) >= 0.5
    ]
    selected_ids = identities({"episodes": selected})
    category_count = Counter(str(row["object_category"]) for row in selected)
    scene_count = Counter(str(row["scene_id"]) for row in selected)
    if category_count != Counter({category: PER_CATEGORY for category in CATEGORIES}):
        raise RuntimeError("v187 category allocation drifted")
    if len(selected_ids) != PANEL_SIZE or selected_ids & excluded:
        raise RuntimeError("v187 identity-disjoint contract failed")
    if max(scene_count.values()) > MAXIMUM_PER_SCENE:
        raise RuntimeError("v187 scene cap drifted")
    selected.sort(key=lambda row: int(row["source_selection_index"]))
    output = {
        "schema": "nav3r-hm3d-objectnav-selection/v187-identity-fresh66",
        "dataset": source.get("dataset"),
        "split": "val",
        "seed": CONTROL_SEED,
        "episode_count": PANEL_SIZE,
        "selection_mode": "exclude_historical_v183_v184_then_hash_milp_category_scene_balance_without_navigation_metrics",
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
        "v183_selection_sha256": sha256_file(args.v183_selection),
        "v184_selection_sha256": sha256_file(args.v184_selection),
        "historically_touched_identity_count": len(historical_ids),
        "v183_identity_count": len(v183_ids),
        "v184_identity_count": len(v184_ids),
        "total_excluded_identity_count": len(excluded),
        "remaining_identity_count_before_selection": len(candidates),
        "remaining_category_counts_before_selection": dict(
            sorted(remaining_by_category.items())
        ),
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
        output, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    output["selection_sha256"] = hashlib.sha256(canonical).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "episodes": len(selected),
                "scenes": len(scene_count),
                "remaining_before": len(candidates),
                "remaining_by_category": dict(sorted(remaining_by_category.items())),
                "selection_sha256": output["selection_sha256"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
