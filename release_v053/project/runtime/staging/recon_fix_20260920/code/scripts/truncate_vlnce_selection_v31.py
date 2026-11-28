#!/usr/bin/env python3
"""Create a provenance-preserving scene-complete prefix of a VLN selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--require-all-source-scenes", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    episodes = source.get("episodes")
    if not isinstance(episodes, list) or not 0 < args.count <= len(episodes):
        raise ValueError("invalid VLN selection prefix count")
    selected = episodes[: args.count]
    source_scenes = {str(row["scene_id"]) for row in episodes}
    selected_scenes = {str(row["scene_id"]) for row in selected}
    if args.require_all_source_scenes and selected_scenes != source_scenes:
        raise RuntimeError("selection prefix does not cover every source train scene")
    output = dict(source)
    output.update(
        {
            "schema": "nav3r-vlnce-scene-complete-training-selection/v31",
            "episode_count": len(selected),
            "unique_scene_count": len(selected_scenes),
            "episodes": selected,
            "selection_sha256": canonical_sha(selected),
            "source_selection": {
                "path": str(args.input.resolve()),
                "sha256": sha256_file(args.input.resolve()),
                "episode_count": len(episodes),
                "unique_scene_count": len(source_scenes),
            },
            "prefix_selection_uses_navigation_outcomes": False,
            "all_source_scenes_covered": selected_scenes == source_scenes,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "episode_count": len(selected),
                "scene_count": len(selected_scenes),
                "all_source_scenes_covered": selected_scenes == source_scenes,
                "selection_sha256": output["selection_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
