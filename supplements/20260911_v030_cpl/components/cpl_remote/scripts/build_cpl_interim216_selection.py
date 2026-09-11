#!/usr/bin/env python3
"""Build a metric-blind, all-36-scene interim subset of fresh917.

The allocation selects exactly six episodes per scene, two from each within-
scene initial-distance tertile, and 36 examples for each official target
category.  Model outcomes are never loaded; a fixed identity hash breaks ties.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


CATEGORIES = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
EXPECTED_SCENES = 36
PER_SCENE = 6
PER_CATEGORY = 36
PER_SCENE_TERTILE = 2
INTERIM_SIZE = EXPECTED_SCENES * PER_SCENE
CONTROL_SEED = 2026090201


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def stable_cost(identity: str, offset: int) -> float:
    value = int(
        hashlib.sha256(f"{CONTROL_SEED}|{identity}".encode()).hexdigest()[:16], 16
    ) / float(2**64)
    return value + offset * 1.0e-12


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh917", type=Path, required=True)
    parser.add_argument("--interim-output", type=Path, required=True)
    parser.add_argument("--remainder-output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.fresh917.read_text(encoding="utf-8"))
    source_rows = list(source.get("episodes") or [])
    scenes = sorted({str(row["scene_id"]) for row in source_rows})
    if not (
        source.get("schema") == "nav3r-hm3d-objectnav-selection/v191-cpl-fresh-of-full-val36"
        and len(source_rows) == 917
        and len(scenes) == EXPECTED_SCENES
    ):
        raise RuntimeError("fresh917 source contract mismatch")

    identities = [str(row["identity_sha256"]) for row in source_rows]
    if len(identities) != len(set(identities)):
        raise RuntimeError("fresh917 contains duplicate identities")

    by_scene: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(source_rows):
        by_scene[str(row["scene_id"])].append((index, row))

    stratum_by_index: dict[int, int] = {}
    for scene in scenes:
        ordered = sorted(
            by_scene[scene],
            key=lambda item: (
                float(item[1]["runtime_initial_dtg_m_audit"]),
                str(item[1]["identity_sha256"]),
            ),
        )
        size = len(ordered)
        for rank, (index, _) in enumerate(ordered):
            stratum_by_index[index] = min(2, (rank * 3) // size)

    constraints: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    for scene in scenes:
        constraints.append(np.asarray([float(str(r["scene_id"]) == scene) for r in source_rows]))
        lower.append(float(PER_SCENE)); upper.append(float(PER_SCENE))
        for stratum in range(3):
            constraints.append(
                np.asarray([
                    float(str(r["scene_id"]) == scene and stratum_by_index[i] == stratum)
                    for i, r in enumerate(source_rows)
                ])
            )
            lower.append(float(PER_SCENE_TERTILE)); upper.append(float(PER_SCENE_TERTILE))
    for category in CATEGORIES:
        constraints.append(
            np.asarray([float(str(r["object_category"]) == category) for r in source_rows])
        )
        lower.append(float(PER_CATEGORY)); upper.append(float(PER_CATEGORY))

    objective = np.asarray(
        [stable_cost(str(row["identity_sha256"]), index) for index, row in enumerate(source_rows)]
    )
    solution = milp(
        c=objective,
        integrality=np.ones(len(source_rows), dtype=np.int32),
        bounds=Bounds(np.zeros(len(source_rows)), np.ones(len(source_rows))),
        constraints=LinearConstraint(
            np.stack(constraints), np.asarray(lower), np.asarray(upper)
        ),
        options={"presolve": True},
    )
    if not solution.success or solution.x is None:
        raise RuntimeError(f"interim216 allocation infeasible: {solution.message}")

    selected_indices = {
        index for index, value in enumerate(solution.x) if float(value) >= 0.5
    }
    interim_rows = [
        {**row, "source_fresh917_index": index, "initial_distance_tertile": stratum_by_index[index]}
        for index, row in enumerate(source_rows)
        if index in selected_indices
    ]
    remainder_rows = [
        {**row, "source_fresh917_index": index}
        for index, row in enumerate(source_rows)
        if index not in selected_indices
    ]
    scene_counts = Counter(str(row["scene_id"]) for row in interim_rows)
    category_counts = Counter(str(row["object_category"]) for row in interim_rows)
    scene_tertiles = Counter(
        (str(row["scene_id"]), int(row["initial_distance_tertile"])) for row in interim_rows
    )
    if not (
        len(interim_rows) == INTERIM_SIZE
        and len(remainder_rows) == 701
        and len(scene_counts) == EXPECTED_SCENES
        and set(scene_counts.values()) == {PER_SCENE}
        and category_counts == Counter({category: PER_CATEGORY for category in CATEGORIES})
        and len(scene_tertiles) == EXPECTED_SCENES * 3
        and set(scene_tertiles.values()) == {PER_SCENE_TERTILE}
        and {str(r["identity_sha256"]) for r in interim_rows}.isdisjoint(
            {str(r["identity_sha256"]) for r in remainder_rows}
        )
    ):
        raise RuntimeError("interim/remainder allocation contract failed")

    common = {
        "dataset": "official HM3D ObjectNav-v2",
        "split": "val",
        "source_fresh917_file_sha256": sha256_file(args.fresh917),
        "source_fresh917_internal_sha256": source.get("selection_sha256"),
        "source_fresh917_episode_count": len(source_rows),
        "model_outcome_metrics_read_or_used": False,
        "selection_uses_initial_task_geometry_only": True,
        "selection_uses_goal_coordinates_for_policy": False,
        "control_seed": CONTROL_SEED,
    }
    interim: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-selection/v191-cpl-interim216-val36",
        **common,
        "selection_mode": "milp_scene6_category36_initial_distance_tertile2_fixed_identity_hash",
        "episode_count": len(interim_rows),
        "unique_scene_count": len(scene_counts),
        "episodes_per_scene": PER_SCENE,
        "episodes_per_scene_distance_tertile": PER_SCENE_TERTILE,
        "category_counts": dict(sorted(category_counts.items())),
        "scene_episode_counts": dict(sorted(scene_counts.items())),
        "episodes": interim_rows,
    }
    interim["selection_sha256"] = canonical_sha(interim)
    remainder: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-selection/v191-cpl-remainder701-after-interim216",
        **common,
        "selection_mode": "fresh917_minus_frozen_interim216",
        "episode_count": len(remainder_rows),
        "unique_scene_count": len({str(row["scene_id"]) for row in remainder_rows}),
        "excluded_interim_selection_sha256": interim["selection_sha256"],
        "episodes": remainder_rows,
    }
    remainder["selection_sha256"] = canonical_sha(remainder)
    write_json(args.interim_output, interim)
    write_json(args.remainder_output, remainder)
    print(json.dumps({
        "status": "passed",
        "interim": len(interim_rows),
        "remainder": len(remainder_rows),
        "scenes": len(scene_counts),
        "category_counts": dict(sorted(category_counts.items())),
        "interim_selection_sha256": interim["selection_sha256"],
        "remainder_selection_sha256": remainder["selection_sha256"],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
