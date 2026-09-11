#!/usr/bin/env python3
"""Freeze the first two v187 identities per ObjectNav category for E3."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = json.loads(args.source.read_text(encoding="utf-8"))
    expected_categories = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
    selected: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for source_index, episode in enumerate(source["episodes"]):
        category = str(episode["object_category"])
        if category in expected_categories and counts[category] < 2:
            selected.append({**episode, "v187_selection_index": source_index})
            counts[category] += 1
    if tuple(sorted(counts)) != tuple(sorted(expected_categories)) or any(
        counts[category] != 2 for category in expected_categories
    ):
        raise RuntimeError(f"unable to freeze two identities per category: {counts}")
    if len(selected) != 12 or len({row["identity_sha256"] for row in selected}) != 12:
        raise RuntimeError("E3 selection is not twelve unique identities")

    payload = {
        "schema": "nav3r-icra2027-v011-e3-memory-profile-selection/v1",
        "dataset": source["dataset"],
        "split": source["split"],
        "selection_mode": (
            "first_two_per_category_in_frozen_v187_selection_order_without_"
            "reading_navigation_or_memory_outcomes"
        ),
        "created_before_profile_outcomes": True,
        "navigation_or_memory_metrics_read_or_used": False,
        "source_selection_file_sha256": sha256_file(args.source),
        "source_selection_internal_sha256": source["selection_sha256"],
        "episode_count": len(selected),
        "category_counts": dict(sorted(counts.items())),
        "unique_scene_count": len({row["scene_id"] for row in selected}),
        "episodes": selected,
    }
    payload["selection_sha256"] = canonical_sha(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
