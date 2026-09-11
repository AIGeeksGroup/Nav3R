#!/usr/bin/env python3
"""Convert the public 3DVLM HM3D subset into Nav3R's posed-RGB-D layout.

Only archives explicitly downloaded by the pinned L40S downloader are read.
For scenes with multiple five-frame episodes, the episode with the largest
camera-centre baseline is selected to make the zplusm/Sim(3) fit less
degenerate.  Source extrinsics are OpenCV world-to-camera; Nav3R camera files
store OpenGL camera-to-world matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE_REPO = "helioom/3dvlm-hm3d_subset"
SOURCE_REVISION = "7a1ea157140e4e672e529f48c4bb904eb94da63f"


def scene_id_from_archive(path: str | Path) -> tuple[str, str]:
    stem = Path(path).stem
    if len(stem) != 17 or not stem[:5].isdigit() or stem[5] != "-":
        raise ValueError(f"Unexpected HM3D archive name: {Path(path).name}")
    scene_id = stem[6:]
    if len(scene_id) != 11 or not scene_id.isalnum():
        raise ValueError(f"Invalid HM3D scene id in {Path(path).name}")
    return stem, scene_id


def opencv_w2c_to_opengl_c2w(w2c: np.ndarray) -> np.ndarray:
    """Convert OpenCV w2c to OpenGL c2w without changing the world frame."""

    matrix = np.asarray(w2c, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"Expected finite [4,4] extrinsic, got {matrix.shape}")
    cv_from_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    return (np.linalg.inv(matrix) @ cv_from_gl).astype(np.float32)


def camera_baseline(w2c_stack: np.ndarray) -> float:
    matrices = np.asarray(w2c_stack, dtype=np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise ValueError(f"Expected [F,4,4] extrinsics, got {matrices.shape}")
    centers = np.linalg.inv(matrices)[:, :3, 3]
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1)
    return float(distances.max(initial=0.0))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    root = destination.resolve()
    with tarfile.open(archive, "r") as handle:
        members = handle.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Links are forbidden in source archive: {member.name}")
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Archive path escapes destination: {member.name}")
        handle.extractall(destination, members=members)


def inspect_episode(path: Path) -> dict[str, object]:
    required = (
        path / "images",
        path / "depth.npy",
        path / "valid_mask.npy",
        path / "extrinsics.npy",
        path / "intrinsics.npy",
        path / "meta.json",
    )
    missing = [str(item) for item in required if not item.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete episode {path}: {missing}")
    depth = np.load(path / "depth.npy", mmap_mode="r")
    valid = np.load(path / "valid_mask.npy", mmap_mode="r")
    extrinsics = np.load(path / "extrinsics.npy")
    intrinsics = np.load(path / "intrinsics.npy")
    images = sorted((path / "images").glob("*.jpg")) + sorted(
        (path / "images").glob("*.png")
    )
    frame_count = len(images)
    if frame_count < 3:
        raise ValueError(f"Episode {path.name} has fewer than three frames")
    if depth.shape[0] != frame_count or valid.shape != depth.shape:
        raise ValueError(f"RGB/depth/mask length mismatch in {path.name}")
    if extrinsics.shape != (frame_count, 4, 4):
        raise ValueError(f"Bad extrinsics shape in {path.name}: {extrinsics.shape}")
    if intrinsics.shape not in ((3, 3), (frame_count, 3, 3)):
        raise ValueError(f"Bad intrinsics shape in {path.name}: {intrinsics.shape}")
    return {
        "path": path,
        "images": images,
        "depth": depth,
        "valid": valid,
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "baseline_m": camera_baseline(extrinsics),
        "meta": json.loads((path / "meta.json").read_text(encoding="utf-8")),
    }


def convert_archive(archive: Path, output_root: Path, extraction_root: Path) -> dict:
    official_scene_id, scene_id = scene_id_from_archive(archive)
    archive_sha = sha256_file(archive)
    unpacked = extraction_root / official_scene_id
    if not unpacked.is_dir():
        unpacked.mkdir(parents=True, exist_ok=False)
        safe_extract(archive, unpacked)
    episodes = [inspect_episode(path) for path in sorted(unpacked.glob("*_ep*")) if path.is_dir()]
    if not episodes:
        raise FileNotFoundError(f"No episode directories found in {archive}")
    selected = max(episodes, key=lambda item: (float(item["baseline_m"]), str(item["path"])))

    split_root = output_root / "scans_train"
    split_root.mkdir(parents=True, exist_ok=True)
    target = split_root / f"hm3d-{scene_id}"
    existing_manifest = target / "conversion_manifest.json"
    if existing_manifest.is_file():
        existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if existing.get("source_archive_sha256") == archive_sha:
            return existing
        raise RuntimeError(f"Refusing to overwrite a different converted scene: {target}")
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite unknown files: {target}")

    with tempfile.TemporaryDirectory(prefix=f".{scene_id}-", dir=split_root) as temp_name:
        temporary = Path(temp_name)
        color_root = temporary / "color"
        depth_root = temporary / "depth"
        camera_root = temporary / "cam"
        color_root.mkdir()
        depth_root.mkdir()
        camera_root.mkdir()
        images = selected["images"]
        depth = selected["depth"]
        valid = selected["valid"]
        extrinsics = selected["extrinsics"]
        intrinsics = selected["intrinsics"]
        for index, image_path in enumerate(images):
            name = f"{index:05d}"
            shutil.copy2(image_path, color_root / f"{name}{image_path.suffix.lower()}")
            depth_m = np.asarray(depth[index], dtype=np.float32)
            valid_mask = np.asarray(valid[index], dtype=bool)
            depth_mm = np.where(valid_mask & np.isfinite(depth_m), depth_m, 0.0)
            depth_mm = np.clip(np.rint(depth_mm * 1000.0), 0, 65535).astype(np.uint16)
            Image.fromarray(depth_mm).save(depth_root / f"{name}.png")
            current_intrinsics = intrinsics if intrinsics.shape == (3, 3) else intrinsics[index]
            np.savez(
                camera_root / f"{name}.npz",
                intrinsics=np.asarray(current_intrinsics, dtype=np.float64),
                pose=opencv_w2c_to_opengl_c2w(extrinsics[index]),
            )
        manifest = {
            "schema": "nav3r-3dvlm-hm3d-conversion/v1",
            "source_repo": SOURCE_REPO,
            "source_revision": SOURCE_REVISION,
            "source_archive": archive.name,
            "source_archive_sha256": archive_sha,
            "source_official_scene_id": official_scene_id,
            "scene_id": scene_id,
            "source_episode": Path(selected["path"]).name,
            "source_episode_meta": selected["meta"],
            "selection": "largest_camera_center_baseline",
            "camera_baseline_m": float(selected["baseline_m"]),
            "frame_count": len(images),
            "source_camera_convention": "OpenCV world_to_camera",
            "output_camera_convention": "OpenGL camera_to_world",
            "depth_unit": "millimetres_uint16",
            "license": "hm3d-matterport-research-only",
        }
        (temporary / "conversion_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(target)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archives-root",
        type=Path,
        default=Path("runtime/ptv3/data/3dvlm_hm3d_subset/hm3d"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runtime/ptv3/data/processed_hm3d_official_train"),
    )
    parser.add_argument(
        "--extraction-root",
        type=Path,
        default=Path("runtime/ptv3/data/3dvlm_hm3d_subset/extracted"),
    )
    parser.add_argument("--scene-id", action="append", default=[])
    args = parser.parse_args()
    archives = sorted(args.archives_root.glob("*.tar"))
    if args.scene_id:
        requested = set(args.scene_id)
        archives = [path for path in archives if scene_id_from_archive(path)[1] in requested]
    if not archives:
        raise SystemExit("No matching HM3D archives found")
    args.extraction_root.mkdir(parents=True, exist_ok=True)
    manifests = [
        convert_archive(path, args.output_root, args.extraction_root) for path in archives
    ]
    summary = {
        "schema": "nav3r-3dvlm-hm3d-conversion-summary/v1",
        "scene_count": len(manifests),
        "scene_ids": [item["scene_id"] for item in manifests],
        "all_camera_baselines_m": [item["camera_baseline_m"] for item in manifests],
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
