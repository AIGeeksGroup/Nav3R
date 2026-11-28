#!/usr/bin/env python3
"""Audit whether reconstructed geometry covers the OVON candidates it supervises.

This is an upstream data gate, not a navigation score.  It measures candidate
and target distances to the trusted zplusm points in the exact fixed reference
frame consumed by Sonata/PTv3.  If targets are absent from the reconstructed
cloud, no point encoder or fusion head can be expected to improve navigation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav3r.integration.mtu3d_ptv3_bridge import (
    transform_mtu3d_hm3d_locations_to_agent_frame,
)
from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
from nav3r.integration.sonata_bridge import (
    prepare_sonata_from_sim3_aligned_navr1_package,
)
from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
    load_feature_memory,
    load_ovon_decisions,
)
from scripts.evaluate_zplusm_pointcloud_geometry import (
    locate_processed_scene,
    unproject_depth_to_world,
    voxel_downsample,
)


DISTANCE_THRESHOLDS_M = (0.25, 0.5, 1.0, 2.0)


def _summarize(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"count": 0}
    result: dict[str, Any] = {
        "count": int(array.size),
        "mean_m": float(array.mean()),
        "median_m": float(np.median(array)),
        "p90_m": float(np.quantile(array, 0.90)),
        "p95_m": float(np.quantile(array, 0.95)),
        "max_m": float(array.max()),
    }
    for threshold in DISTANCE_THRESHOLDS_M:
        result[f"within_{threshold:g}m"] = float((array <= threshold).mean())
    return result


def _official_scene_id(feature_root: Path, scene_id: str) -> str:
    matches = sorted(feature_root.glob(f"*-{scene_id}_*.pth"))
    if not matches:
        raise FileNotFoundError(f"No MTU3D feature file for {scene_id}")
    return matches[0].name.split("_")[0]


def _candidate_locations(
    sample: dict[str, Any],
    memory: dict[int, dict[str, list[Any]]],
    sample_index: int,
    reference_pose: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    object_boxes = []
    for object_id in sample["object_ids"]:
        record = memory[object_id]
        choice = int(sample_index) % len(record["object_box"])
        object_boxes.append(torch.as_tensor(record["object_box"][choice]).float())
    boxes = torch.stack(object_boxes)
    frontiers = torch.as_tensor(
        sample["frontiers_mtu3d_xzy"], dtype=torch.float32
    ).reshape(-1, 3)
    frontier_boxes = torch.cat((frontiers, torch.zeros_like(frontiers)), dim=-1)
    query_locs = torch.cat((boxes, frontier_boxes), dim=0)
    target = torch.zeros(len(query_locs), dtype=torch.bool)
    if sample["is_object_decision"]:
        for object_id in sample["target_object_ids"]:
            target[sample["object_ids"].index(object_id)] = True
    else:
        target[len(boxes) + int(sample["target_frontier_index"])] = True
    batch = {"query_locs": query_locs.unsqueeze(0)}
    transform_mtu3d_hm3d_locations_to_agent_frame(batch, reference_pose)
    is_object = np.arange(len(query_locs)) < len(boxes)
    return (
        batch["query_locs"][0, :, :3].cpu().numpy(),
        is_object,
        target.cpu().numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--vle-root", type=Path, required=True)
    parser.add_argument("--reconstruction-root", type=Path, required=True)
    parser.add_argument(
        "--processed-root",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional processed RGB-D root. When supplied with "
            "--point-source all_rgbd, the audit uses every synchronized depth "
            "frame only to estimate the maximum trajectory coverage available "
            "to a future multi-window reconstruction."
        ),
    )
    parser.add_argument(
        "--point-source",
        choices=("reconstruction", "all_rgbd"),
        default="reconstruction",
    )
    parser.add_argument("--depth-stride", type=int, default=4)
    parser.add_argument("--coverage-voxel-m", type=float, default=0.05)
    parser.add_argument("--decisions-per-scene", type=int, default=64)
    parser.add_argument(
        "--dataset-split",
        choices=("validation", "train"),
        default="validation",
        help="Choose manifest validation scenes/val_seen or training scenes/train.",
    )
    parser.add_argument("--scene-id", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    for name in (
        "manifest",
        "feature_root",
        "vle_root",
        "reconstruction_root",
        "output",
    ):
        value = getattr(args, name)
        if not value.is_absolute():
            setattr(args, name, (project_root / value).resolve())

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not manifest.get("leakage_check_passed"):
        raise RuntimeError("Manifest leakage gate failed")

    pooled: dict[str, list[float]] = {
        "all_objects": [],
        "all_frontiers": [],
        "target_objects": [],
        "target_frontiers": [],
        "non_target_objects": [],
        "non_target_frontiers": [],
    }
    scene_results = []
    manifest_key = (
        "selected_train_scene_ids"
        if args.dataset_split == "train"
        else "validation_scene_ids"
    )
    annotation_split = "train" if args.dataset_split == "train" else "val_seen"
    scene_ids = list(manifest[manifest_key])
    if args.scene_id:
        requested = set(args.scene_id)
        unknown = requested.difference(scene_ids)
        if unknown:
            raise ValueError(
                f"Requested scenes are not in {args.dataset_split}: {sorted(unknown)}"
            )
        scene_ids = [scene_id for scene_id in scene_ids if scene_id in requested]
    for scene_id in scene_ids:
        official_id = _official_scene_id(args.feature_root, scene_id)
        memory = load_feature_memory(
            sorted(args.feature_root.glob(f"{official_id}_*.pth"))
        )
        samples = load_ovon_decisions(
            args.vle_root / annotation_split / f"{official_id}.json",
            visible_feature_ids=set(memory),
            limit=args.decisions_per_scene,
        )
        root = args.reconstruction_root / scene_id
        reference = json.loads((root / "fixed_reference.json").read_text())
        reference_pose = torch.as_tensor(
            reference["reference_camera_c2w_opengl"], dtype=torch.float32
        )
        if args.point_source == "reconstruction":
            alignment = json.loads((root / "sim3_alignment.json").read_text())
            with np.load(root / "zplusm_scene_input.npz", allow_pickle=False) as source:
                package = {key: source[key] for key in source.files}
            prepared = prepare_sonata_from_sim3_aligned_navr1_package(
                package,
                sim3_reconstruction_to_habitat=np.asarray(alignment["sim3_matrix"]),
                reference_camera_c2w_opengl=np.asarray(
                    reference["reference_camera_c2w_opengl"]
                ),
                config=PTV3PreprocessConfig(**reference["preprocess_config"]),
            )
            points = np.asarray(prepared["agent_coord"], dtype=np.float32)
            alignment_rmse_m = float(alignment["rmse_m"])
            point_frame_count = int(len(package["poses_c2w"]))
        else:
            if not args.processed_root:
                raise ValueError("--point-source all_rgbd requires --processed-root")
            processed_scene = locate_processed_scene(scene_id, args.processed_root)
            world_parts = []
            depth_files = sorted((processed_scene / "depth").glob("*.png"))
            for depth_path in depth_files:
                with Image.open(depth_path) as depth_image:
                    depth = np.asarray(depth_image, dtype=np.float32) / 1000.0
                camera_path = processed_scene / "cam" / f"{depth_path.stem}.npz"
                with np.load(camera_path, allow_pickle=False) as camera:
                    intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
                    pose = np.asarray(camera["pose"], dtype=np.float64)
                world_parts.append(
                    unproject_depth_to_world(
                        depth,
                        intrinsics,
                        pose,
                        stride=args.depth_stride,
                    )
                )
            if not world_parts:
                raise RuntimeError(f"No synchronized RGB-D frames for {scene_id}")
            world_points = voxel_downsample(
                np.concatenate(world_parts, axis=0), args.coverage_voxel_m
            )
            # The candidate helper produces the exact current-agent frame used
            # by the fusion code. Apply the same world-to-agent transform here.
            rotation = np.asarray(reference_pose[:3, :3], dtype=np.float64)
            translation = np.asarray(reference_pose[:3, 3], dtype=np.float64)
            camera_gl_to_agent = np.asarray(
                [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                dtype=np.float64,
            )
            world_to_agent_rotation = camera_gl_to_agent @ rotation.T
            world_to_agent_translation = -world_to_agent_rotation @ translation
            points = (
                world_points @ world_to_agent_rotation.T
                + world_to_agent_translation
            ).astype(np.float32)
            alignment_rmse_m = 0.0
            point_frame_count = len(depth_files)
        tree = cKDTree(points)
        local = {key: [] for key in pooled}
        decision_records = []
        for sample_index, sample in enumerate(samples):
            locations, is_object, is_target = _candidate_locations(
                sample, memory, sample_index, reference_pose
            )
            distances = np.asarray(tree.query(locations, k=1, workers=-1)[0])
            masks = {
                "all_objects": is_object,
                "all_frontiers": ~is_object,
                "target_objects": is_object & is_target,
                "target_frontiers": (~is_object) & is_target,
                "non_target_objects": is_object & (~is_target),
                "non_target_frontiers": (~is_object) & (~is_target),
            }
            for name, mask in masks.items():
                values = distances[mask].astype(float).tolist()
                local[name].extend(values)
                pooled[name].extend(values)
            decision_records.append(
                {
                    "sample_index": sample_index,
                    "episode_id": sample["episode_id"],
                    "sub_episode_id": sample["sub_episode_id"],
                    "time_step": sample["time_step"],
                    "is_object_decision": sample["is_object_decision"],
                    "candidate_count": int(len(distances)),
                    # These all-candidate fields are label independent and can
                    # be used for a predeclared coverage-conditioned diagnostic
                    # without selecting examples by target or model outcome.
                    "all_candidate_median_m": float(np.median(distances)),
                    "all_candidate_within_0.5m": float((distances <= 0.5).mean()),
                    "all_candidate_within_1m": float((distances <= 1.0).mean()),
                    "all_candidate_within_2m": float((distances <= 2.0).mean()),
                    # Target coverage is retained only for upstream auditing;
                    # it must never drive subset selection or training.
                    "target_distance_m": float(distances[is_target].min()),
                }
            )
        scene_results.append(
            {
                "scene_id": scene_id,
                "official_id": official_id,
                "decision_count": len(samples),
                "trusted_point_count": int(len(points)),
                "point_frame_count": point_frame_count,
                "alignment_rmse_m": alignment_rmse_m,
                "distance_to_nearest_trusted_point": {
                    name: _summarize(values) for name, values in local.items()
                },
                "decision_records": decision_records,
            }
        )

    result = {
        "schema": "nav3r-ptv3-input-target-coverage/v1",
        "status": "complete",
        "scope": "upstream_geometry_coverage_not_navigation_accuracy",
        "point_source": args.point_source,
        "dataset_split": args.dataset_split,
        "validation_scene_count": len(scene_results),
        "distance_thresholds_m": list(DISTANCE_THRESHOLDS_M),
        "aggregate": {name: _summarize(values) for name, values in pooled.items()},
        "scenes": scene_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
