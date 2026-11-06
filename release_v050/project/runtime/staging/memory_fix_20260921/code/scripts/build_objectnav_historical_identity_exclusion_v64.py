#!/usr/bin/env python3
"""Lock exact HM3D-val episode identities touched by historical rollouts.

The public validation scenes were used during earlier pipeline diagnosis.  A
new evaluation can therefore be fresh only at the episode level, not at the
scene level.  This utility records that limitation and emits an identity-only
exclusion manifest without consulting navigation metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_scene(value: Any) -> str:
    name = str(value).replace("\\", "/").rsplit("/", 1)[-1]
    return name.removesuffix(".basis.glb")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    content = args.dataset_root / args.split / "content"
    val_scenes = {
        path.name.removesuffix(".json.gz")
        for path in content.glob("*.json.gz")
    }
    if not val_scenes:
        raise RuntimeError(f"no official split scenes under {content}")

    touched: dict[str, str] = {}
    contributing: set[Path] = set()
    malformed_identity_count = 0
    for path in sorted(args.record_root.rglob("records_*.jsonl")):
        contributes = False
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                scene = canonical_scene(row.get("scene_id", ""))
                if scene not in val_scenes:
                    continue
                identity = str(row.get("identity_sha256", ""))
                if len(identity) != 64:
                    malformed_identity_count += 1
                    continue
                previous = touched.get(identity)
                if previous is not None and previous != scene:
                    raise RuntimeError(
                        f"historical identity {identity} maps to two scenes"
                    )
                touched[identity] = scene
                contributes = True
        if contributes:
            contributing.add(path.resolve())

    if not touched:
        raise RuntimeError("no historical HM3D-val identities were found")
    touched_scenes = set(touched.values())
    payload = {
        "schema": "nav3r-objectnav-historical-identity-exclusion/v64",
        "status": "pass",
        "split": args.split,
        "selection_role": "identity_only_exclusion_not_an_efficacy_sample",
        "navigation_metrics_read_or_used": False,
        "historically_touched_identity_count": len(touched),
        "historically_touched_scene_count": len(touched_scenes),
        "official_split_scene_count": len(val_scenes),
        "all_official_validation_scenes_historically_touched": (
            touched_scenes == val_scenes
        ),
        "untouched_scene_count": len(val_scenes - touched_scenes),
        "malformed_identity_count_skipped": malformed_identity_count,
        "episodes": [
            {"identity_sha256": identity, "scene_id": touched[identity]}
            for identity in sorted(touched)
        ],
        "contributing_record_files": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in sorted(contributing)
        ],
    }
    if not payload["all_official_validation_scenes_historically_touched"]:
        raise RuntimeError(
            "historical inventory changed: a scene-pristine panel is possible"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "pass",
                "output": str(args.output.resolve()),
                "identities": len(touched),
                "scenes": len(touched_scenes),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
