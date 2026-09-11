#!/usr/bin/env python3
"""Build a deterministic identity-fresh, category-balanced v183 val panel."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


CATEGORIES = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
PER_CATEGORY = 11
PANEL_SIZE = len(CATEGORIES) * PER_CATEGORY
CONTROL_SEED = 2026082301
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.source_selection.read_text(encoding="utf-8"))
    exclusion = json.loads(args.historical_exclusion.read_text(encoding="utf-8"))
    if not (
        source.get("split") == "val"
        and len(source.get("episodes") or []) == 386
        and exclusion.get("schema")
        == "nav3r-objectnav-historical-identity-exclusion/v64"
        and exclusion.get("navigation_metrics_read_or_used") is False
    ):
        raise RuntimeError("v183 fresh-panel source or exclusion manifest drifted")
    excluded = {str(row["identity_sha256"]) for row in exclusion["episodes"]}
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
        raise RuntimeError("not enough historically untouched identities per category")

    selected: list[dict[str, Any]] = []
    category_count: Counter[str] = Counter()
    scene_count: Counter[str] = Counter()
    scene_category_count: Counter[tuple[str, str]] = Counter()
    selected_ids: set[str] = set()
    while len(selected) < PANEL_SIZE:
        progressed = False
        for category in CATEGORIES:
            if category_count[category] >= PER_CATEGORY:
                continue
            eligible = [
                row
                for row in by_category[category]
                if str(row["identity_sha256"]) not in selected_ids
                and scene_count[str(row["scene_id"])] < MAXIMUM_PER_SCENE
            ]
            if not eligible:
                raise RuntimeError(f"v183 scene-balanced selection stalled: {category}")
            eligible.sort(
                key=lambda row: (
                    scene_count[str(row["scene_id"])],
                    scene_category_count[(str(row["scene_id"]), category)],
                    stable_key(str(row["identity_sha256"])),
                )
            )
            row = eligible[0]
            identity = str(row["identity_sha256"])
            scene = str(row["scene_id"])
            selected.append(row)
            selected_ids.add(identity)
            category_count[category] += 1
            scene_count[scene] += 1
            scene_category_count[(scene, category)] += 1
            progressed = True
        if not progressed:
            raise RuntimeError("v183 selection made no progress")

    if category_count != Counter({category: PER_CATEGORY for category in CATEGORIES}):
        raise RuntimeError("v183 category allocation drifted")
    if max(scene_count.values()) > MAXIMUM_PER_SCENE:
        raise RuntimeError("v183 scene cap drifted")
    if selected_ids & excluded or len(selected_ids) != PANEL_SIZE:
        raise RuntimeError("v183 fresh identity contract failed")
    selected.sort(key=lambda row: int(row["source_selection_index"]))
    selection_core = {
        "schema": "nav3r-hm3d-objectnav-selection/v183-identity-fresh66",
        "dataset": source.get("dataset"),
        "split": "val",
        "seed": CONTROL_SEED,
        "episode_count": PANEL_SIZE,
        "selection_mode": (
            "identity_only_historical_exclusion_then_category_balanced_"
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
        "historically_touched_identity_count": len(excluded),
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
