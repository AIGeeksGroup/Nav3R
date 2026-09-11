#!/usr/bin/env python3
"""Count valid OVON training decisions without initializing either model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--vle-root", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.project_root.resolve()
    resolve = lambda path: path if path.is_absolute() else root / path
    manifest_path = resolve(args.manifest)
    feature_root = resolve(args.feature_root)
    vle_root = resolve(args.vle_root)
    processed_root = resolve(args.processed_root)
    output = resolve(args.output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    scenes = []
    for scene_id in manifest["selected_train_scene_ids"]:
        conversion = json.loads(
            (
                processed_root
                / "scans_train"
                / f"hm3d-{scene_id}"
                / "conversion_manifest.json"
            ).read_text(encoding="utf-8")
        )
        official_id = conversion["source_official_scene_id"]
        visible = set()
        feature_files = sorted(feature_root.glob(f"{official_id}_*.pth"))
        for path in feature_files:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                raise TypeError(f"Unexpected feature payload in {path}")
            visible.update(int(key) for key in payload)
            del payload

        annotation = json.loads(
            (vle_root / "train" / f"{official_id}.json").read_text(
                encoding="utf-8"
            )
        )
        object_count = 0
        frontier_count = 0
        for episode_id in sorted(annotation, key=lambda value: int(value)):
            for sub_episode in annotation[episode_id]:
                for decision in sub_episode["decision_list"]:
                    object_ids = [
                        int(value) - 1
                        for value in decision["object_list"]
                        if int(value) != 0 and int(value) - 1 in visible
                    ]
                    if not object_ids or len(object_ids) > 300:
                        continue
                    if bool(decision["is_object_decision"]):
                        targets = [
                            int(value.split("_")[1]) - 1
                            for value in decision["best_object_idx"]
                        ]
                        if not any(value in object_ids for value in targets):
                            continue
                        object_count += 1
                    else:
                        frontier_index = int(decision["best_frontier_idx"])
                        if not 0 <= frontier_index < len(decision["frontier_list"]):
                            continue
                        frontier_count += 1
        scenes.append(
            {
                "scene_id": scene_id,
                "official_id": official_id,
                "feature_file_count": len(feature_files),
                "visible_object_count": len(visible),
                "valid_object_decisions": object_count,
                "valid_frontier_decisions": frontier_count,
                "valid_decisions": object_count + frontier_count,
                "balanced_capacity": 2 * min(object_count, frontier_count),
            }
        )

    payload = {
        "schema": "nav3r-ptv3-training-decision-capacity/v1",
        "status": "complete",
        "scene_count": len(scenes),
        "minimum_balanced_capacity": min(
            scene["balanced_capacity"] for scene in scenes
        ),
        "total_valid_decisions": sum(scene["valid_decisions"] for scene in scenes),
        "scenes": scenes,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
