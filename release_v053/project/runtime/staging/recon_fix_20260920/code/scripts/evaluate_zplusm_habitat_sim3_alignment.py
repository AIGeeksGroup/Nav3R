#!/usr/bin/env python3
"""Measure scene-level zplusm-to-Habitat alignment from camera correspondences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nav3r.integration.sim3_alignment import estimate_sim3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-package", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rmse-m", type=float, default=None)
    args = parser.parse_args()

    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    camera_files = [Path(path) for path in provenance["selected_camera_files"]]
    target_centers = []
    for camera_file in camera_files:
        with np.load(camera_file, allow_pickle=False) as camera:
            target_centers.append(np.asarray(camera["pose"], dtype=np.float64)[:3, 3])
    target_centers = np.stack(target_centers)
    with np.load(args.scene_package, allow_pickle=False) as package:
        predicted_poses = np.asarray(package["poses_c2w"], dtype=np.float64)
    source_centers = predicted_poses[:, :3, 3]
    if len(source_centers) != len(target_centers):
        raise RuntimeError(
            f"Predicted/actual camera counts differ: {len(source_centers)} vs {len(target_centers)}"
        )
    alignment = estimate_sim3(source_centers, target_centers)
    result = {
        "schema": "nav3r-zplusm-habitat-sim3-alignment/v1",
        "scene_id": provenance["scene_id"],
        "camera_correspondences": len(source_centers),
        "source_frame": "zplusm_reconstruction_world",
        "target_frame": "habitat_world_xyz_y_up",
        "scale": alignment["scale"],
        "rmse_m": alignment["rmse_m"],
        "median_error_m": alignment["median_error_m"],
        "max_error_m": alignment["max_error_m"],
        "rotation_determinant": alignment["rotation_determinant"],
        "sim3_matrix": np.asarray(alignment["matrix"]).tolist(),
        "training_alignment_allowed": (
            args.max_rmse_m is None or alignment["rmse_m"] <= args.max_rmse_m
        ),
        "quality_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["training_alignment_allowed"]:
        raise SystemExit(
            f"Alignment RMSE {alignment['rmse_m']:.4f} m exceeds {args.max_rmse_m:.4f} m"
        )


if __name__ == "__main__":
    main()
