#!/usr/bin/env python3
"""Build metric-blind val36 selections for v187_cpl and v191_cpl.

The input must be the all-reachable official HM3D ObjectNav-v2 validation
manifest produced by the byte-pinned v187 runner.  Selection depends only on
episode identity, target category, and scene identity; no navigation outcome
or goal coordinate participates in the allocation.
"""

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
PANEL_SIZE = 66
EXPECTED_SCENES = 36
CONTROL_SEED = 2026090102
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


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def stable_cost(identity: str, offset: int) -> float:
    value = int(
        hashlib.sha256(f"{CONTROL_SEED}|{identity}".encode()).hexdigest()[:16],
        16,
    ) / float(2**64)
    return value + offset * 1.0e-12


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-selection", type=Path, required=True)
    parser.add_argument("--panel-output", type=Path, required=True)
    parser.add_argument("--fresh-output", type=Path, required=True)
    parser.add_argument("--smoke-output", type=Path, required=True)
    args = parser.parse_args()

    full = json.loads(args.full_selection.read_text(encoding="utf-8"))
    full_rows = list(full.get("episodes") or [])
    scenes = sorted({str(row["scene_id"]) for row in full_rows})
    if not (
        full.get("schema") == "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout"
        and full.get("split") == "val"
        and len(full_rows) == int(full.get("episode_count", -1))
        and len(scenes) == EXPECTED_SCENES
        and int(full.get("unique_scene_count", -1)) == EXPECTED_SCENES
    ):
        raise RuntimeError("full val36 source contract mismatch")

    identities = [str(row["identity_sha256"]) for row in full_rows]
    if len(identities) != len(set(identities)):
        raise RuntimeError("full validation manifest contains duplicate identities")

    candidates = [
        {
            **{field: row[field] for field in EPISODE_FIELDS},
            "source_selection_index": index,
        }
        for index, row in enumerate(full_rows)
    ]
    category_pool = Counter(str(row["object_category"]) for row in candidates)
    if any(category_pool[category] < PER_CATEGORY for category in CATEGORIES):
        raise RuntimeError(f"insufficient category pool: {category_pool}")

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
    # Sixty-six episodes over 36 scenes gives a deterministic one-or-two
    # episode allocation.  This explicitly enforces the requested val36
    # coverage while preventing any scene from dominating the small panel.
    for scene in scenes:
        constraint_rows.append(
            np.asarray(
                [float(str(row["scene_id"]) == scene) for row in candidates],
                dtype=np.float64,
            )
        )
        lower.append(1.0)
        upper.append(2.0)

    objective = np.asarray(
        [stable_cost(str(row["identity_sha256"]), index) for index, row in enumerate(candidates)],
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
        raise RuntimeError(f"val36 balanced allocation infeasible: {solution.message}")

    selected = [
        row for row, value in zip(candidates, solution.x) if float(value) >= 0.5
    ]
    selected.sort(key=lambda row: int(row["source_selection_index"]))
    category_counts = Counter(str(row["object_category"]) for row in selected)
    scene_counts = Counter(str(row["scene_id"]) for row in selected)
    selected_ids = {str(row["identity_sha256"]) for row in selected}
    if not (
        len(selected) == PANEL_SIZE
        and category_counts == Counter({category: PER_CATEGORY for category in CATEGORIES})
        and len(scene_counts) == EXPECTED_SCENES
        and min(scene_counts.values()) == 1
        and max(scene_counts.values()) == 2
    ):
        raise RuntimeError("selected panel failed its allocation contract")

    panel: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-selection/v187-cpl-val36-balanced66",
        "dataset": "official HM3D ObjectNav-v2",
        "split": "val",
        "seed": CONTROL_SEED,
        "episode_count": PANEL_SIZE,
        "selection_mode": "hash_milp_six_category_balance_all36_scene_coverage_without_navigation_metrics",
        "category_counts": dict(sorted(category_counts.items())),
        "unique_scene_count": len(scene_counts),
        "minimum_episodes_per_scene": min(scene_counts.values()),
        "maximum_episodes_per_scene": max(scene_counts.values()),
        "scene_episode_counts": dict(sorted(scene_counts.items())),
        "freshness_scope": "model_split_unseen_val; benchmark_wide_replication_not_research-history-pristine",
        "navigation_metrics_read_or_used": False,
        "navigation_metric_fields_copied_to_output": False,
        "uses_goal_coordinates_for_policy": False,
        "source_full_selection_sha256": sha256_file(args.full_selection),
        "source_full_selection_internal_sha256": full.get("selection_sha256"),
        "source_full_episode_count": len(full_rows),
        "allocation_solver": {
            "name": "scipy.optimize.milp",
            "success": bool(solution.success),
            "status": int(solution.status),
            "message": str(solution.message),
            "objective_uses_navigation_metrics": False,
        },
        "episodes": selected,
    }
    panel["selection_sha256"] = canonical_sha(panel)
    write_json(args.panel_output, panel)

    fresh_rows = [
        row for row in full_rows if str(row["identity_sha256"]) not in selected_ids
    ]
    fresh_scenes = Counter(str(row["scene_id"]) for row in fresh_rows)
    fresh_categories = Counter(str(row["object_category"]) for row in fresh_rows)
    if len(fresh_rows) + len(selected) != len(full_rows):
        raise RuntimeError("fresh/prior union count mismatch")
    fresh: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-selection/v191-cpl-fresh-of-full-val36",
        "dataset": "official HM3D ObjectNav-v2",
        "split": "val",
        "selection_mode": "all_val36_reachable_identities_minus_frozen_v187_cpl_identity66",
        "episode_count": len(fresh_rows),
        "unique_scene_count": len(fresh_scenes),
        "scene_episode_counts": dict(sorted(fresh_scenes.items())),
        "category_counts": dict(sorted(fresh_categories.items())),
        "source_full_episode_count": len(full_rows),
        "excluded_prior_episode_count": len(selected_ids),
        "prior_identity_overlap_count": 0,
        "full_union_count": len(fresh_rows) + len(selected_ids),
        "navigation_metrics_read_or_used": False,
        "navigation_metric_fields_copied_to_output": False,
        "source_full_selection_sha256": sha256_file(args.full_selection),
        "source_prior_selection_sha256": sha256_file(args.panel_output),
        "selection_sha256": canonical_sha(fresh_rows),
        "episodes": fresh_rows,
    }
    write_json(args.fresh_output, fresh)

    original_formal_scenes = {
        "4ok3usBNeis", "5cdEh9F2hJL", "6s7QHgap2fW", "GLAQ4DNUx5U",
        "HY1NcmCgn3n", "VBzV5z6i1WS", "bxsVRursffK", "h1zeeAwLh9Z",
        "k1cupFYWXJ6", "mL8ThkuaVTM", "p53SfW6mjZe", "qyAac8rV8Zk",
        "yr17PDCnDDW", "ziup5kvtCCR",
    }
    smoke_rows: list[dict[str, Any]] = []
    smoke_scenes: set[str] = set()
    for row in selected:
        scene = str(row["scene_id"])
        if scene in original_formal_scenes or scene in smoke_scenes:
            continue
        smoke_rows.append(row)
        smoke_scenes.add(scene)
        if len(smoke_rows) == 2:
            break
    if len(smoke_rows) != 2:
        raise RuntimeError("could not form a two-new-scene smoke panel")
    smoke = {
        "schema": "nav3r-hm3d-objectnav-selection/v187-cpl-smoke2-new-scenes",
        "dataset": "official HM3D ObjectNav-v2",
        "split": "val",
        "episode_count": 2,
        "unique_scene_count": 2,
        "selection_mode": "first_two_distinct_new_scenes_from_frozen_v187_cpl_panel",
        "navigation_metrics_read_or_used": False,
        "source_prior_selection_sha256": sha256_file(args.panel_output),
        "episodes": smoke_rows,
    }
    smoke["selection_sha256"] = canonical_sha(smoke)
    write_json(args.smoke_output, smoke)

    print(
        json.dumps(
            {
                "status": "passed",
                "full": len(full_rows),
                "panel": len(selected),
                "panel_scenes": len(scene_counts),
                "fresh": len(fresh_rows),
                "smoke_scenes": sorted(smoke_scenes),
                "panel_selection_sha256": panel["selection_sha256"],
                "fresh_selection_sha256": fresh["selection_sha256"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
