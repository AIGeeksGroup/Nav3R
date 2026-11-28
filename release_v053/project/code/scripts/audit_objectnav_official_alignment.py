#!/usr/bin/env python3
"""Fail-closed audit of the official HM3D ObjectNav-v2 evaluation assets.

The script compares the extracted episode files byte-for-byte with Meta's
official ``objectnav_hm3d_v2.zip``.  It then validates episode/category/goal
references, the frozen selection identities, and the selected HM3D scene
assets.  No model, scene, or dataset payload is copied out of the machine.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
import zipfile


OFFICIAL_CATEGORIES = {"bed", "chair", "plant", "sofa", "toilet", "tv_monitor"}
ZIP_PREFIX = "objectnav_hm3d_v2/"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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


def episode_identity(
    *, split: str, scene_id: str, episode_index: int, episode: Mapping[str, Any]
) -> str:
    return canonical_sha(
        {
            "dataset": "HM3D ObjectNav-v2",
            "split": split,
            "scene_id": scene_id,
            "episode_index": int(episode_index),
            "episode_id": str(episode.get("episode_id", episode_index)),
            "object_category": str(episode["object_category"]),
        }
    )


def parse_gzip_json(payload: bytes, *, source: str) -> dict[str, Any]:
    try:
        result = json.loads(gzip.decompress(payload).decode("utf-8"))
    except Exception as error:  # pragma: no cover - fail-closed diagnostic
        raise RuntimeError(f"cannot parse {source}: {error}") from error
    if not isinstance(result, dict):
        raise TypeError(f"{source} must contain a JSON object")
    return result


def resolve_goals(content: Mapping[str, Any], episode: Mapping[str, Any]) -> list[Any]:
    goals = episode.get("goals")
    if goals:
        return list(goals)
    by_category = content.get("goals_by_category") or {}
    key = episode.get("goals_key")
    if key in by_category:
        return list(by_category[key])
    category = str(episode["object_category"])
    matches = [
        value
        for goal_key, value in by_category.items()
        if goal_key == category or goal_key.endswith("_" + category)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"cannot resolve one goals_by_category entry for {category}: {len(matches)}"
        )
    return list(matches[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--official-zip", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    official_zip = args.official_zip.resolve()
    scene_root = args.scene_root.resolve()
    selection_path = args.selection.resolve()
    for path in (dataset_root, official_zip, scene_root, selection_path):
        if not path.exists():
            raise FileNotFoundError(path)

    extracted_root = dataset_root / args.split
    if not extracted_root.is_dir():
        raise FileNotFoundError(extracted_root)

    with zipfile.ZipFile(official_zip) as archive:
        official_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith(f"{ZIP_PREFIX}{args.split}/")
            and name.endswith(".json.gz")
        )
        if not official_names:
            raise RuntimeError(f"no {args.split} JSON.GZ members in {official_zip}")
        official_payloads = {
            name.removeprefix(f"{ZIP_PREFIX}{args.split}/"): archive.read(name)
            for name in official_names
        }

    extracted_paths = sorted(extracted_root.rglob("*.json.gz"))
    extracted_payloads = {
        path.relative_to(extracted_root).as_posix(): path.read_bytes()
        for path in extracted_paths
    }
    official_keys = set(official_payloads)
    extracted_keys = set(extracted_payloads)
    missing = sorted(official_keys - extracted_keys)
    extra = sorted(extracted_keys - official_keys)
    byte_mismatches = sorted(
        key
        for key in official_keys & extracted_keys
        if sha256_bytes(official_payloads[key]) != sha256_bytes(extracted_payloads[key])
    )
    if missing or extra or byte_mismatches:
        raise RuntimeError(
            "official dataset mismatch: "
            f"missing={missing}, extra={extra}, byte_mismatches={byte_mismatches}"
        )

    category_counts: Counter[str] = Counter()
    episode_count = 0
    total_goal_instances = 0
    total_viewpoints = 0
    content_by_scene: dict[str, dict[str, Any]] = {}
    identity_index: dict[str, dict[str, Any]] = {}
    content_members = sorted(
        key for key in official_payloads if key.startswith("content/")
    )
    for member in content_members:
        scene_id = Path(member).name.removesuffix(".json.gz")
        content = parse_gzip_json(official_payloads[member], source=member)
        content_by_scene[scene_id] = content
        episodes = content.get("episodes") or []
        for index, episode in enumerate(episodes):
            category = str(episode.get("object_category", ""))
            if category not in OFFICIAL_CATEGORIES:
                raise RuntimeError(
                    f"unexpected category {category!r} in {scene_id} episode {index}"
                )
            if len(episode.get("start_position", [])) != 3:
                raise RuntimeError(f"invalid start_position in {scene_id} episode {index}")
            if len(episode.get("start_rotation", [])) != 4:
                raise RuntimeError(f"invalid start_rotation in {scene_id} episode {index}")
            episode_scene = str(episode.get("scene_id", ""))
            if scene_id not in episode_scene:
                raise RuntimeError(
                    f"scene reference mismatch: content={scene_id}, episode={episode_scene}"
                )
            goals = resolve_goals(content, episode)
            if not goals:
                raise RuntimeError(f"no goals in {scene_id} episode {index}")
            viewpoint_count = sum(len(goal.get("view_points") or []) for goal in goals)
            if viewpoint_count < 1:
                raise RuntimeError(f"no official viewpoints in {scene_id} episode {index}")
            identity = episode_identity(
                split=args.split,
                scene_id=scene_id,
                episode_index=index,
                episode=episode,
            )
            if identity in identity_index:
                raise RuntimeError(f"duplicate episode identity {identity}")
            identity_index[identity] = {
                "scene_id": scene_id,
                "episode_index": index,
                "episode_id": str(episode.get("episode_id", index)),
                "object_category": category,
                "viewpoint_count": viewpoint_count,
            }
            category_counts[category] += 1
            episode_count += 1
            total_goal_instances += len(goals)
            total_viewpoints += viewpoint_count

    if set(category_counts) != OFFICIAL_CATEGORIES:
        raise RuntimeError(f"category set mismatch: {sorted(category_counts)}")

    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = selection.get("episodes") or []
    if len(selected) != int(selection.get("episode_count", -1)):
        raise RuntimeError("selection episode_count does not match episodes list")
    selected_ids: set[str] = set()
    selected_categories: Counter[str] = Counter()
    selected_scenes: set[str] = set()
    scene_assets: list[dict[str, Any]] = []
    for item in selected:
        identity = str(item["identity_sha256"])
        official = identity_index.get(identity)
        if official is None:
            raise RuntimeError(f"selection identity not in official data: {identity}")
        if identity in selected_ids:
            raise RuntimeError(f"duplicate selection identity: {identity}")
        for key in ("scene_id", "episode_id", "object_category"):
            if str(item[key]) != str(official[key]):
                raise RuntimeError(
                    f"selection {key} mismatch for {identity}: "
                    f"{item[key]!r} != {official[key]!r}"
                )
        if int(item["episode_index"]) != int(official["episode_index"]):
            raise RuntimeError(f"selection episode_index mismatch for {identity}")
        scene_id = str(item["scene_id"])
        scene_dirs = sorted((scene_root / args.split).glob(f"*-{scene_id}"))
        if len(scene_dirs) != 1:
            raise RuntimeError(
                f"expected one scene directory for {scene_id}, found {len(scene_dirs)}"
            )
        glb = scene_dirs[0] / f"{scene_id}.basis.glb"
        navmesh = scene_dirs[0] / f"{scene_id}.basis.navmesh"
        if not glb.is_file() or glb.stat().st_size <= 0:
            raise FileNotFoundError(glb)
        if not navmesh.is_file() or navmesh.stat().st_size <= 0:
            raise FileNotFoundError(navmesh)
        scene_assets.append(
            {
                "scene_id": scene_id,
                "basis_glb_bytes": glb.stat().st_size,
                "basis_glb_sha256": sha256_file(glb),
                "basis_navmesh_bytes": navmesh.stat().st_size,
                "basis_navmesh_sha256": sha256_file(navmesh),
                "semantic_assets_present": any(
                    path.name.endswith((".semantic.glb", ".semantic.txt", ".scn"))
                    for path in scene_dirs[0].iterdir()
                    if path.is_file()
                ),
            }
        )
        selected_ids.add(identity)
        selected_categories[str(item["object_category"])] += 1
        selected_scenes.add(scene_id)

    if len(selected_scenes) != len(selected):
        raise RuntimeError("selection is not one episode per unique scene")
    if set(selected_categories) != OFFICIAL_CATEGORIES:
        raise RuntimeError(
            f"selection category set mismatch: {sorted(selected_categories)}"
        )

    report = {
        "schema": "nav3r-objectnav-official-asset-audit/v1",
        "status": "passed",
        "official_source": (
            "https://dl.fbaipublicfiles.com/habitat/data/datasets/"
            "objectnav/hm3d/v2/objectnav_hm3d_v2.zip"
        ),
        "official_zip": str(official_zip),
        "official_zip_bytes": official_zip.stat().st_size,
        "official_zip_sha256": sha256_file(official_zip),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "json_gz_file_count": len(official_payloads),
        "content_scene_count": len(content_members),
        "episode_count": episode_count,
        "category_counts": dict(sorted(category_counts.items())),
        "goal_instance_references": total_goal_instances,
        "official_viewpoint_references": total_viewpoints,
        "byte_exact_to_official_archive": True,
        "missing_files": [],
        "extra_files": [],
        "byte_mismatches": [],
        "selection_path": str(selection_path),
        "selection_sha256": sha256_file(selection_path),
        "selected_episode_count": len(selected),
        "selected_unique_scene_count": len(selected_scenes),
        "selected_category_counts": dict(sorted(selected_categories.items())),
        "selected_scene_assets": scene_assets,
        "selected_scene_assets_load_test_required_separately": True,
        "note": (
            "Semantic assets are not used by this RGB-D/viewpoint evaluator; "
            "their presence is reported to distinguish the minimal basis-GLB "
            "runtime package from the full HM3D-Semantics distribution."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
