#!/usr/bin/env python3
"""Evaluate aligned zplusm point clouds against held-out HM3D RGB-D geometry.

The camera-trajectory Sim(3) fit used by the PTv3 bridge is intentionally not
treated as a point-cloud quality metric.  This script independently unprojects
the synchronized HM3D depth maps, aligns the exported zplusm cloud with the
already-frozen Sim(3), and reports symmetric nearest-neighbour geometry metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


DEFAULT_THRESHOLDS_M = (0.05, 0.10, 0.20)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unproject_depth_to_world(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    pose_c2w_opengl: np.ndarray,
    *,
    stride: int = 2,
    minimum_depth_m: float = 0.05,
    maximum_depth_m: float = 12.0,
) -> np.ndarray:
    """Unproject a z-depth image into Habitat/OpenGL world coordinates."""

    depth = np.asarray(depth_m, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    pose = np.asarray(pose_c2w_opengl, dtype=np.float64)
    if depth.ndim != 2 or intrinsics.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError("Expected depth [H,W], intrinsics [3,3], pose [4,4]")
    if stride < 1:
        raise ValueError("stride must be positive")
    rows = np.arange(0, depth.shape[0], stride, dtype=np.int64)
    cols = np.arange(0, depth.shape[1], stride, dtype=np.int64)
    vv, uu = np.meshgrid(rows, cols, indexing="ij")
    z = depth[vv, uu]
    valid = (
        np.isfinite(z)
        & (z >= float(minimum_depth_m))
        & (z <= float(maximum_depth_m))
    )
    z = z[valid]
    u = uu[valid].astype(np.float64)
    v = vv[valid].astype(np.float64)
    x = (u - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y_down = (v - intrinsics[1, 2]) * z / intrinsics[1, 1]
    # RGB-D images use OpenCV pixels (+x right, +y down, +z forward), while
    # Habitat poses are OpenGL camera-to-world (+x right, +y up, -z forward).
    camera_opengl = np.stack((x, -y_down, -z), axis=1)
    return (
        camera_opengl @ pose[:3, :3].T + pose[:3, 3]
    ).astype(np.float32)


def apply_sim3(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or matrix.shape != (4, 4):
        raise ValueError("Expected points [N,3] and Sim(3) [4,4]")
    return (points @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)


def voxel_downsample(points: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Deterministically average points in metric voxels."""

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Expected a non-empty [N,3] point array")
    if voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be positive")
    origin = points.min(axis=0)
    grid = np.floor((points - origin) / float(voxel_size_m)).astype(np.int64)
    _, inverse = np.unique(grid, axis=0, return_inverse=True)
    sums = np.zeros((int(inverse.max()) + 1, 3), dtype=np.float64)
    counts = np.bincount(inverse).astype(np.float64)
    np.add.at(sums, inverse, points)
    return (sums / counts[:, None]).astype(np.float32)


def symmetric_geometry_metrics(
    reference_points: np.ndarray,
    reconstructed_points: np.ndarray,
    *,
    thresholds_m: Iterable[float] = DEFAULT_THRESHOLDS_M,
) -> dict[str, object]:
    reference = np.asarray(reference_points, dtype=np.float64)
    reconstruction = np.asarray(reconstructed_points, dtype=np.float64)
    if len(reference) == 0 or len(reconstruction) == 0:
        raise ValueError("Reference and reconstruction point clouds must be non-empty")
    accuracy_distances = cKDTree(reference).query(reconstruction, workers=-1)[0]
    completeness_distances = cKDTree(reconstruction).query(reference, workers=-1)[0]
    thresholds: dict[str, dict[str, float]] = {}
    for threshold in thresholds_m:
        precision = float(np.mean(accuracy_distances <= threshold))
        recall = float(np.mean(completeness_distances <= threshold))
        fscore = 2.0 * precision * recall / max(precision + recall, 1e-12)
        thresholds[f"{threshold:.2f}m"] = {
            "precision": precision,
            "recall": recall,
            "fscore": float(fscore),
        }
    return {
        "accuracy_m": {
            "mean": float(np.mean(accuracy_distances)),
            "median": float(np.median(accuracy_distances)),
            "p90": float(np.percentile(accuracy_distances, 90.0)),
            "p95": float(np.percentile(accuracy_distances, 95.0)),
        },
        "completeness_m": {
            "mean": float(np.mean(completeness_distances)),
            "median": float(np.median(completeness_distances)),
            "p90": float(np.percentile(completeness_distances, 90.0)),
            "p95": float(np.percentile(completeness_distances, 95.0)),
        },
        "thresholds": thresholds,
    }


def locate_processed_scene(scene_id: str, roots: list[Path]) -> Path:
    candidates = []
    for root in roots:
        candidates.extend(
            [
                root / "scans_train" / f"hm3d-{scene_id}",
                root / "scans_test" / f"hm3d-{scene_id}",
                root / f"hm3d-{scene_id}",
            ]
        )
    for candidate in candidates:
        if (candidate / "depth").is_dir() and (candidate / "cam").is_dir():
            return candidate
    raise FileNotFoundError(
        f"No processed RGB-D scene for {scene_id}; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def evaluate_scene(
    reconstruction_dir: Path,
    processed_roots: list[Path],
    *,
    depth_stride: int,
    voxel_size_m: float,
) -> dict[str, object]:
    scene_id = reconstruction_dir.name
    package_path = reconstruction_dir / "zplusm_scene_input.npz"
    alignment_path = reconstruction_dir / "sim3_alignment.json"
    provenance_path = reconstruction_dir / "provenance.json"
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    processed_scene = locate_processed_scene(scene_id, processed_roots)

    with np.load(package_path, allow_pickle=False) as package:
        reconstructed_raw = np.asarray(package["point_cloud_world"], dtype=np.float32)
        confidence = np.asarray(package["point_confidence"], dtype=np.float32)
    reconstructed = apply_sim3(reconstructed_raw, alignment["sim3_matrix"])
    finite_reconstruction = np.isfinite(reconstructed).all(axis=1) & np.isfinite(confidence)
    reconstructed = reconstructed[finite_reconstruction]
    confidence = confidence[finite_reconstruction]

    reference_parts = []
    frame_details = []
    for frame_name in provenance["selected_frame_names"]:
        stem = Path(frame_name).stem
        depth_path = processed_scene / "depth" / f"{stem}.png"
        camera_path = processed_scene / "cam" / f"{stem}.npz"
        depth = np.asarray(Image.open(depth_path), dtype=np.float32) / 1000.0
        with np.load(camera_path, allow_pickle=False) as camera:
            intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
            pose = np.asarray(camera["pose"], dtype=np.float64)
        points = unproject_depth_to_world(
            depth,
            intrinsics,
            pose,
            stride=depth_stride,
        )
        reference_parts.append(points)
        frame_details.append(
            {
                "frame": frame_name,
                "valid_reference_points_before_voxelization": int(len(points)),
                "depth_sha256": sha256_file(depth_path),
                "camera_sha256": sha256_file(camera_path),
            }
        )
    reference = voxel_downsample(np.concatenate(reference_parts, axis=0), voxel_size_m)
    reconstructed_voxels = voxel_downsample(reconstructed, voxel_size_m)
    metrics = symmetric_geometry_metrics(reference, reconstructed_voxels)

    confidence_cutoff = float(np.quantile(confidence, 0.75))
    high_confidence = reconstructed[confidence >= confidence_cutoff]
    high_confidence_metrics = symmetric_geometry_metrics(
        reference,
        voxel_downsample(high_confidence, voxel_size_m),
    )
    scene_gate = {
        "accuracy_median_le_0.15m": metrics["accuracy_m"]["median"] <= 0.15,
        "fscore_0.20m_ge_0.60": metrics["thresholds"]["0.20m"]["fscore"] >= 0.60,
    }
    return {
        "scene_id": scene_id,
        "processed_scene": str(processed_scene),
        "selected_frame_count": len(frame_details),
        "reference_voxels": int(len(reference)),
        "reconstruction_input_points": int(len(reconstructed_raw)),
        "reconstruction_finite_points": int(len(reconstructed)),
        "reconstruction_voxels": int(len(reconstructed_voxels)),
        "alignment_camera_rmse_m_context_only": float(alignment["rmse_m"]),
        "sim3_scale_context_only": float(alignment["scale"]),
        "metrics": metrics,
        "high_confidence_top_quartile_metrics": high_confidence_metrics,
        "gate": scene_gate,
        "passed": all(scene_gate.values()),
        "frames": frame_details,
        "inputs": {
            "package": str(package_path),
            "package_sha256": sha256_file(package_path),
            "alignment": str(alignment_path),
            "alignment_sha256": sha256_file(alignment_path),
            "provenance": str(provenance_path),
            "provenance_sha256": sha256_file(provenance_path),
        },
    }


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction-root", type=Path, required=True)
    parser.add_argument(
        "--processed-root",
        type=Path,
        action="append",
        required=True,
        help="Repeat for each possible processed_hm3d root.",
    )
    parser.add_argument("--scene-id", action="append", default=[])
    parser.add_argument("--depth-stride", type=int, default=2)
    parser.add_argument("--voxel-size-m", type=float, default=0.03)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reconstruction_root = args.reconstruction_root.resolve()
    processed_roots = [path.resolve() for path in args.processed_root]
    requested = set(args.scene_id)
    scene_dirs = sorted(
        path
        for path in reconstruction_root.iterdir()
        if path.is_dir()
        and (not requested or path.name in requested)
        and (path / "zplusm_scene_input.npz").is_file()
    )
    results = []
    errors = []
    for scene_dir in scene_dirs:
        try:
            results.append(
                evaluate_scene(
                    scene_dir,
                    processed_roots,
                    depth_stride=args.depth_stride,
                    voxel_size_m=args.voxel_size_m,
                )
            )
        except Exception as exc:  # preserve all scene failures in one audit artifact
            errors.append({"scene_id": scene_dir.name, "error": f"{type(exc).__name__}: {exc}"})

    accuracy_medians = [item["metrics"]["accuracy_m"]["median"] for item in results]
    completeness_medians = [
        item["metrics"]["completeness_m"]["median"] for item in results
    ]
    fscore_010 = [item["metrics"]["thresholds"]["0.10m"]["fscore"] for item in results]
    individual_pass_rate = float(np.mean([item["passed"] for item in results])) if results else 0.0
    aggregate = {
        "evaluated_scenes": len(results),
        "errors": len(errors),
        "scene_median_accuracy_median_m": median(accuracy_medians) if results else None,
        "scene_median_completeness_median_m": median(completeness_medians) if results else None,
        "scene_median_fscore_0.10m": median(fscore_010) if results else None,
        "individual_scene_pass_rate": individual_pass_rate,
    }
    # Thresholds are fixed before real results are inspected.  The median gates
    # test geometric fidelity, while the pass-rate gate prevents a good median
    # from hiding several catastrophic scenes.
    gates = {
        "all_requested_scenes_evaluated": len(errors) == 0 and len(results) == len(scene_dirs),
        "median_accuracy_le_0.10m": bool(results) and median(accuracy_medians) <= 0.10,
        "median_completeness_le_0.20m": bool(results) and median(completeness_medians) <= 0.20,
        "median_fscore_0.10m_ge_0.50": bool(results) and median(fscore_010) >= 0.50,
        "individual_scene_pass_rate_ge_0.90": individual_pass_rate >= 0.90,
    }
    payload = {
        "schema": "nav3r-zplusm-pointcloud-geometry-audit/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "purpose": "independent RGB-D geometry validation before PTv3",
        "metric_definition": {
            "accuracy": "reconstruction-to-reference nearest-neighbour distance",
            "completeness": "reference-to-reconstruction nearest-neighbour distance",
            "reference": "selected HM3D depth frames unprojected with supplied intrinsics and poses",
            "alignment": "frozen camera-only Sim(3); no point-level ICP or metric fitting",
            "thresholds_m": list(DEFAULT_THRESHOLDS_M),
        },
        "configuration": {
            "reconstruction_root": str(reconstruction_root),
            "processed_roots": [str(path) for path in processed_roots],
            "depth_stride": args.depth_stride,
            "voxel_size_m": args.voxel_size_m,
            "requested_scene_ids": sorted(requested),
        },
        "aggregate": aggregate,
        "gates": gates,
        "errors": errors,
        "scenes": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "aggregate": aggregate, "gates": gates}, indent=2))
    if payload["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
