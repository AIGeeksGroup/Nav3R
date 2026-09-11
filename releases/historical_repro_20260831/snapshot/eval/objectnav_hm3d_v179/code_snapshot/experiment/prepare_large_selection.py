#!/usr/bin/env python3
"""Build a deterministic 66-episode selection compatible with frozen v16.

Only frozen selection metadata is used. No model output, trajectory result, or
navigation metric is read. The original 12 identities are excluded, each of the
six categories contributes 11 episodes, and start/navmesh snap is <= 0.1 mm as
required by the unchanged v16 runtime.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(
    "/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
    "physbench_nav3r_objectnav_20260814"
)
ORIGINAL_12 = ROOT / (
    "runtime/objectnav_hm3d_v2/"
    "formal_mtu3d_nav3r_ggf_v16_20260815/selection.json"
)
POOL = ROOT / (
    "runtime/objectnav_hm3d_v2/"
    "formal_v30_heldout390_20260816/selection.json"
)
OUTPUT = ROOT / (
    "runtime/staging/v179_global_semantic_b64_large_objectnav_20260822/"
    "selection_large66_v16_compatible.json"
)
MAXIMUM_START_NAVMESH_SNAP_M = 0.0001
CATEGORIES = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"]
PER_CATEGORY = 11


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_sha(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


old = read(ORIGINAL_12)
pool = read(POOL)
old_ids = {row["identity_sha256"] for row in old["episodes"]}
old_scenes = {row["scene_id"] for row in old["episodes"]}
pool_order = {
    row["identity_sha256"]: index for index, row in enumerate(pool["episodes"])
}

candidates = [
    row
    for row in pool["episodes"]
    if row["identity_sha256"] not in old_ids
    and float(row.get("start_navmesh_snap_distance_m_audit", 999.0))
    <= MAXIMUM_START_NAVMESH_SNAP_M
]
candidate_counts = Counter(row["object_category"] for row in candidates)
for category in CATEGORIES:
    assert candidate_counts[category] >= PER_CATEGORY, (
        category,
        candidate_counts[category],
    )

# Round-robin categories and minimize current scene count. This is a frozen,
# outcome-independent way to obtain broad scene coverage without cherry-picking.
selected: list[dict] = []
selected_ids: set[str] = set()
scene_counts: Counter[str] = Counter()
for _slot in range(PER_CATEGORY):
    for category in CATEGORIES:
        eligible = [
            row
            for row in candidates
            if row["object_category"] == category
            and row["identity_sha256"] not in selected_ids
        ]
        row = min(
            eligible,
            key=lambda item: (
                scene_counts[item["scene_id"]],
                pool_order[item["identity_sha256"]],
            ),
        )
        selected.append(row)
        selected_ids.add(row["identity_sha256"])
        scene_counts[row["scene_id"]] += 1

assert len(selected) == 66
assert len(selected_ids) == 66
assert not (selected_ids & old_ids)
assert max(
    float(row["start_navmesh_snap_distance_m_audit"]) for row in selected
) <= MAXIMUM_START_NAVMESH_SNAP_M
assert Counter(row["object_category"] for row in selected) == Counter(
    {category: PER_CATEGORY for category in CATEGORIES}
)

result = dict(pool)
result["schema"] = "nav3r-hm3d-objectnav-selection/v179-v16-compatible"
result["selection_mode"] = "deterministic_scene_balanced_v16_compatible"
result["episodes"] = selected
result["episode_count"] = len(selected)
result["maximum_navmesh_snap_m"] = MAXIMUM_START_NAVMESH_SNAP_M
result["category_counts"] = dict(
    sorted(Counter(row["object_category"] for row in selected).items())
)
result["scene_episode_counts"] = dict(sorted(scene_counts.items()))
result["unique_scene_count"] = len(scene_counts)
result["duplicate_scene_episode_count"] = len(selected) - len(scene_counts)
result["excluded_identity_ids"] = sorted(
    set(result.get("excluded_identity_ids", [])) | old_ids
)
result["v179_derivation"] = {
    "rule": "category_round_robin_then_min_scene_count_then_frozen_pool_order",
    "per_category": PER_CATEGORY,
    "maximum_start_navmesh_snap_m": MAXIMUM_START_NAVMESH_SNAP_M,
    "original_12_file_sha256": hashlib.sha256(ORIGINAL_12.read_bytes()).hexdigest(),
    "pool_file_sha256": hashlib.sha256(POOL.read_bytes()).hexdigest(),
    "uses_model_outputs_or_navigation_metrics": False,
}
result.pop("selection_sha256", None)
result["selection_sha256"] = canonical_sha(result)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(
    json.dumps(
        {
            "output": str(OUTPUT),
            "file_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
            "selection_sha256": result["selection_sha256"],
            "episode_count": len(selected),
            "scene_count": len(scene_counts),
            "old_identity_overlap": len(selected_ids & old_ids),
            "old_scene_overlap": len(set(scene_counts) & old_scenes),
            "maximum_start_navmesh_snap_m": max(
                float(row["start_navmesh_snap_distance_m_audit"])
                for row in selected
            ),
            "category_counts": result["category_counts"],
        },
        ensure_ascii=False,
        indent=2,
    )
)
