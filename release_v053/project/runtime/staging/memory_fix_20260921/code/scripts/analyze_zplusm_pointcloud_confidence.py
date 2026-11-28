#!/usr/bin/env python3
"""Diagnose confidence/coverage trade-offs in one aligned zplusm package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_zplusm_pointcloud_geometry import (
    apply_sim3,
    locate_processed_scene,
    symmetric_geometry_metrics,
    unproject_depth_to_world,
    voxel_downsample,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction-dir", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-stride", type=int, default=2)
    parser.add_argument("--voxel-size-m", type=float, default=0.03)
    parser.add_argument("--pointmap-height", type=int, default=392)
    parser.add_argument("--pointmap-width", type=int, default=518)
    args = parser.parse_args()

    reconstruction_dir = args.reconstruction_dir.resolve()
    scene_id = reconstruction_dir.name
    provenance = json.loads(
        (reconstruction_dir / "provenance.json").read_text(encoding="utf-8")
    )
    alignment = json.loads(
        (reconstruction_dir / "sim3_alignment.json").read_text(encoding="utf-8")
    )
    with np.load(reconstruction_dir / "zplusm_scene_input.npz", allow_pickle=False) as data:
        raw_points = np.asarray(data["point_cloud_world"], dtype=np.float32)
        confidence = np.asarray(data["point_confidence"], dtype=np.float32)
        predicted_poses = np.asarray(data["poses_c2w"], dtype=np.float64)
        predicted_intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
    points = apply_sim3(raw_points, alignment["sim3_matrix"])
    valid = np.isfinite(points).all(axis=1) & np.isfinite(confidence)
    points = points[valid]
    confidence = confidence[valid]

    scene_root = locate_processed_scene(scene_id, [args.processed_root.resolve()])
    reference_parts = []
    camera_centers = []
    ground_truth_poses = []
    scaled_ground_truth_intrinsics = []
    per_view = []
    points_per_view = args.pointmap_height * args.pointmap_width
    dense_pixel_correspondence_available = (
        len(points) == len(provenance["selected_frame_names"]) * points_per_view
    )
    for frame_name in provenance["selected_frame_names"]:
        view_index = len(reference_parts)
        stem = Path(frame_name).stem
        depth = np.asarray(Image.open(scene_root / "depth" / f"{stem}.png"), dtype=np.float32) / 1000.0
        with np.load(scene_root / "cam" / f"{stem}.npz", allow_pickle=False) as camera:
            intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
            pose = np.asarray(camera["pose"], dtype=np.float64)
        camera_centers.append(pose[:3, 3])
        ground_truth_poses.append(pose)
        reference_parts.append(
            unproject_depth_to_world(
                depth,
                intrinsics,
                pose,
                stride=args.depth_stride,
            )
        )
        if dense_pixel_correspondence_available:
            resized_depth = cv2.resize(
                depth,
                (args.pointmap_width, args.pointmap_height),
                interpolation=cv2.INTER_NEAREST,
            )
            scaled_intrinsics = intrinsics.copy()
            scaled_intrinsics[0, :] *= args.pointmap_width / depth.shape[1]
            scaled_intrinsics[1, :] *= args.pointmap_height / depth.shape[0]
            scaled_ground_truth_intrinsics.append(scaled_intrinsics)
            paired_reference = unproject_depth_to_world(
                resized_depth, scaled_intrinsics, pose, stride=1
            )
            start = view_index * points_per_view
            stop = start + points_per_view
            valid_depth = (
                np.isfinite(resized_depth)
                & (resized_depth >= 0.05)
                & (resized_depth <= 12.0)
            ).reshape(-1)
            predicted_view = points[start:stop][valid_depth]
            confidence_view = confidence[start:stop][valid_depth]
            direct_error = np.linalg.norm(predicted_view - paired_reference, axis=1)
            radial_truth = np.linalg.norm(paired_reference - pose[:3, 3], axis=1)
            radial_predicted = np.linalg.norm(predicted_view - pose[:3, 3], axis=1)
            per_view.append(
                {
                    "view_index": view_index,
                    "frame": frame_name,
                    "direct_pixel_error_m": {
                        "median": float(np.median(direct_error)),
                        "p90": float(np.percentile(direct_error, 90.0)),
                        "within_0.10m": float(np.mean(direct_error <= 0.10)),
                        "within_0.20m": float(np.mean(direct_error <= 0.20)),
                    },
                    "radial_depth_ratio_predicted_over_truth": {
                        "median": float(np.median(radial_predicted / np.maximum(radial_truth, 1e-6))),
                        "p10": float(np.percentile(radial_predicted / np.maximum(radial_truth, 1e-6), 10.0)),
                        "p90": float(np.percentile(radial_predicted / np.maximum(radial_truth, 1e-6), 90.0)),
                    },
                    "confidence_median": float(np.median(confidence_view)),
                    "camera_center": pose[:3, 3].tolist(),
                }
            )
    reference = voxel_downsample(np.concatenate(reference_parts), args.voxel_size_m)
    camera_centers_array = np.asarray(camera_centers, dtype=np.float64)
    ground_truth_poses_array = np.asarray(ground_truth_poses, dtype=np.float64)
    scaled_ground_truth_intrinsics_array = np.asarray(
        scaled_ground_truth_intrinsics, dtype=np.float64
    )
    camera_steps = np.linalg.norm(np.diff(camera_centers_array, axis=0), axis=1)
    reference_tree = cKDTree(reference)
    point_error = reference_tree.query(points, workers=-1)[0]
    correlation = spearmanr(confidence, point_error).statistic

    quantiles = np.linspace(0.0, 1.0, 11)
    cutoffs = np.quantile(confidence, quantiles)
    bands = []
    for index in range(10):
        lower = cutoffs[index]
        upper = cutoffs[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == 9 else confidence < upper
        )
        error = point_error[mask]
        band_points = points[mask]
        bands.append(
            {
                "confidence_percentile": [int(index * 10), int((index + 1) * 10)],
                "confidence_range": [float(lower), float(upper)],
                "points": int(mask.sum()),
                "voxels_3cm": int(len(voxel_downsample(band_points, args.voxel_size_m))),
                "accuracy_median_m": float(np.median(error)),
                "precision_0.10m": float(np.mean(error <= 0.10)),
                "precision_0.20m": float(np.mean(error <= 0.20)),
            }
        )

    progressive = []
    for percentile in (0, 10, 25, 50, 75, 90):
        cutoff = float(np.quantile(confidence, percentile / 100.0))
        subset = points[confidence >= cutoff]
        subset_voxels = voxel_downsample(subset, args.voxel_size_m)
        metrics = symmetric_geometry_metrics(reference, subset_voxels)
        progressive.append(
            {
                "minimum_confidence_percentile": percentile,
                "minimum_confidence": cutoff,
                "points": int(len(subset)),
                "voxels_3cm": int(len(subset_voxels)),
                "metrics": metrics,
            }
        )

    consensus_results = []
    calibrated_variants = []
    if dense_pixel_correspondence_available:
        view_ids = np.repeat(
            np.arange(len(provenance["selected_frame_names"]), dtype=np.int16),
            points_per_view,
        )
        for consensus_voxel_m in (0.05, 0.10, 0.20):
            origin = points.min(axis=0)
            grid = np.floor((points - origin) / consensus_voxel_m).astype(np.int64)
            _, inverse = np.unique(grid, axis=0, return_inverse=True)
            voxel_count = int(inverse.max()) + 1
            view_voxel = np.unique(
                np.column_stack((inverse, view_ids)), axis=0
            )
            support = np.bincount(view_voxel[:, 0], minlength=voxel_count)
            # First item per voxel after sorting is the highest-confidence point.
            order = np.lexsort((-confidence, inverse))
            first = np.concatenate(([True], inverse[order][1:] != inverse[order][:-1]))
            representatives = order[first]
            representative_voxels = inverse[representatives]
            for minimum_support in (1, 2, 3):
                supported = support[representative_voxels] >= minimum_support
                for confidence_percentile in (0, 25, 40, 50):
                    cutoff = float(np.quantile(confidence, confidence_percentile / 100.0))
                    selected = representatives[
                        supported & (confidence[representatives] >= cutoff)
                    ]
                    if len(selected) == 0:
                        continue
                    selected_voxels = voxel_downsample(points[selected], args.voxel_size_m)
                    metrics = symmetric_geometry_metrics(reference, selected_voxels)
                    consensus_results.append(
                        {
                            "consensus_voxel_m": consensus_voxel_m,
                            "minimum_view_support": minimum_support,
                            "minimum_confidence_percentile": confidence_percentile,
                            "selected_points": int(len(selected)),
                            "evaluation_voxels_3cm": int(len(selected_voxels)),
                            "metrics": metrics,
                        }
                    )

        sim3 = np.asarray(alignment["sim3_matrix"], dtype=np.float64)
        sim3_scale = float(alignment["scale"])
        sim3_rotation = sim3[:3, :3] / sim3_scale
        opencv_from_opengl = np.diag([1.0, -1.0, -1.0])
        calibrated_parts_predicted_pose = []
        calibrated_parts_ground_truth_pose = []
        calibrated_parts_aligned_depth_ground_truth_pose = []
        pose_diagnostics = []
        rows, cols = np.meshgrid(
            np.arange(args.pointmap_height, dtype=np.float64),
            np.arange(args.pointmap_width, dtype=np.float64),
            indexing="ij",
        )
        for view_index in range(len(ground_truth_poses_array)):
            start = view_index * points_per_view
            stop = start + points_per_view
            source_points = raw_points[start:stop].astype(np.float64)
            source_pose = predicted_poses[view_index]
            camera_points = (source_points - source_pose[:3, 3]) @ source_pose[:3, :3]
            # Stream3R pose decoding is OpenCV c2w (+z forward, +y down).
            # Habitat poses are OpenGL c2w (-z forward, +y up).
            depth_metric = camera_points[:, 2] * sim3_scale
            target_intrinsics = scaled_ground_truth_intrinsics_array[view_index]
            x = (
                (cols.reshape(-1) - target_intrinsics[0, 2])
                * depth_metric
                / target_intrinsics[0, 0]
            )
            y = -(
                (rows.reshape(-1) - target_intrinsics[1, 2])
                * depth_metric
                / target_intrinsics[1, 1]
            )
            calibrated_camera = np.stack((x, y, -depth_metric), axis=1)

            aligned_center = apply_sim3(
                source_pose[None, :3, 3], sim3
            )[0].astype(np.float64)
            source_rotation_opengl = source_pose[:3, :3] @ opencv_from_opengl
            aligned_rotation = sim3_rotation @ source_rotation_opengl
            calibrated_parts_predicted_pose.append(
                calibrated_camera @ aligned_rotation.T + aligned_center
            )
            target_pose = ground_truth_poses_array[view_index]
            calibrated_parts_ground_truth_pose.append(
                calibrated_camera @ target_pose[:3, :3].T + target_pose[:3, 3]
            )
            aligned_view = points[start:stop].astype(np.float64)
            aligned_in_target_camera = (
                aligned_view - target_pose[:3, 3]
            ) @ target_pose[:3, :3]
            aligned_depth = -aligned_in_target_camera[:, 2]
            aligned_x = (
                (cols.reshape(-1) - target_intrinsics[0, 2])
                * aligned_depth
                / target_intrinsics[0, 0]
            )
            aligned_y = -(
                (rows.reshape(-1) - target_intrinsics[1, 2])
                * aligned_depth
                / target_intrinsics[1, 1]
            )
            calibrated_from_aligned = np.stack(
                (aligned_x, aligned_y, -aligned_depth), axis=1
            )
            calibrated_parts_aligned_depth_ground_truth_pose.append(
                calibrated_from_aligned @ target_pose[:3, :3].T + target_pose[:3, 3]
            )
            rotation_delta = target_pose[:3, :3].T @ aligned_rotation
            angle = np.degrees(
                np.arccos(np.clip((np.trace(rotation_delta) - 1.0) / 2.0, -1.0, 1.0))
            )
            pose_diagnostics.append(
                {
                    "view_index": view_index,
                    "predicted_intrinsics": predicted_intrinsics[view_index].tolist(),
                    "scaled_ground_truth_intrinsics": target_intrinsics.tolist(),
                    "focal_ratio_predicted_over_ground_truth": [
                        float(predicted_intrinsics[view_index, 0, 0] / target_intrinsics[0, 0]),
                        float(predicted_intrinsics[view_index, 1, 1] / target_intrinsics[1, 1]),
                    ],
                    "aligned_center_error_m": float(
                        np.linalg.norm(aligned_center - target_pose[:3, 3])
                    ),
                    "aligned_rotation_error_deg": float(angle),
                }
            )

        for name, variant_points in (
            (
                "known_intrinsics_aligned_predicted_pose",
                np.concatenate(calibrated_parts_predicted_pose),
            ),
            (
                "known_intrinsics_ground_truth_pose",
                np.concatenate(calibrated_parts_ground_truth_pose),
            ),
            (
                "known_intrinsics_ground_truth_pose_from_aligned_depth",
                np.concatenate(calibrated_parts_aligned_depth_ground_truth_pose),
            ),
        ):
            valid_variant = np.isfinite(variant_points).all(axis=1)
            variant_voxels = voxel_downsample(
                variant_points[valid_variant], args.voxel_size_m
            )
            calibrated_variants.append(
                {
                    "name": name,
                    "voxels_3cm": int(len(variant_voxels)),
                    "metrics": symmetric_geometry_metrics(reference, variant_voxels),
                }
            )
    else:
        pose_diagnostics = []

    payload = {
        "schema": "nav3r-zplusm-confidence-coverage-diagnostic/v1",
        "scene_id": scene_id,
        "package_points": int(len(points)),
        "reference_voxels_3cm": int(len(reference)),
        "confidence_point_error_spearman": float(correlation),
        "camera_trajectory": {
            "centers": camera_centers_array.tolist(),
            "steps_m": camera_steps.tolist(),
            "path_length_m": float(camera_steps.sum()),
            "endpoint_span_m": float(np.linalg.norm(camera_centers_array[-1] - camera_centers_array[0])),
        },
        "dense_pixel_correspondence_available": dense_pixel_correspondence_available,
        "per_view_pixel_correspondence": per_view,
        "reference_bbox_m": {
            "minimum": reference.min(axis=0).tolist(),
            "maximum": reference.max(axis=0).tolist(),
            "extent": np.ptp(reference, axis=0).tolist(),
        },
        "reconstruction_bbox_m": {
            "minimum": points.min(axis=0).tolist(),
            "maximum": points.max(axis=0).tolist(),
            "extent": np.ptp(points, axis=0).tolist(),
        },
        "confidence_decile_bands": bands,
        "progressive_minimum_confidence": progressive,
        "multiview_consensus_grid_search": consensus_results,
        "camera_calibration_diagnostics": pose_diagnostics,
        "calibrated_pointmap_variants": calibrated_variants,
        "alignment_is_camera_only": True,
        "point_level_icp_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {
        "scene_id": scene_id,
        "package_points": len(points),
        "reference_voxels_3cm": len(reference),
        "confidence_point_error_spearman": correlation,
        "progressive": [
            {
                "minimum_confidence_percentile": item["minimum_confidence_percentile"],
                "voxels_3cm": item["voxels_3cm"],
                "accuracy_median_m": item["metrics"]["accuracy_m"]["median"],
                "completeness_median_m": item["metrics"]["completeness_m"]["median"],
                "fscore_0.10m": item["metrics"]["thresholds"]["0.10m"]["fscore"],
                "fscore_0.20m": item["metrics"]["thresholds"]["0.20m"]["fscore"],
            }
            for item in progressive
        ],
        "best_consensus_fscore_0.10m": (
            max(
                consensus_results,
                key=lambda item: item["metrics"]["thresholds"]["0.10m"]["fscore"],
            )
            if consensus_results
            else None
        ),
        "best_consensus_fscore_0.20m": (
            max(
                consensus_results,
                key=lambda item: item["metrics"]["thresholds"]["0.20m"]["fscore"],
            )
            if consensus_results
            else None
        ),
        "calibrated_pointmap_variants": calibrated_variants,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
