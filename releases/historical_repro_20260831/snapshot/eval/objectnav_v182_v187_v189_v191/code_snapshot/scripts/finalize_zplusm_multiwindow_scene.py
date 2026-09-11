#!/usr/bin/env python3
"""Finalize one multi-window scene after per-window geometry gates."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=131072)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()

    root = args.project_root.resolve()
    python = root / "runtime" / "ptv3" / "conda_env" / "bin" / "python"
    plan = json.loads(args.plan.read_text())
    flattened = [
        window
        for segment in plan["planning"]["segments"]
        for window in segment["windows"]
    ]
    if len(flattened) != len(plan["windows"]):
        raise RuntimeError("Plan window metadata is inconsistent")

    passed = []
    failed = []
    for index in range(len(plan["windows"])):
        status_path = (
            root
            / "runtime"
            / "ptv3"
            / "status"
            / f"zplusm_multiwindow_{args.scene_id}_{args.tag}_{index:03d}.json"
        )
        status = None
        if status_path.is_file():
            status = json.loads(status_path.read_text()).get("status")
        if status == "passed":
            passed.append(index)
        else:
            failed.append({"window_index": index, "status": status})

    uncovered_groups = []
    for segment in plan["planning"]["segments"]:
        required = set(range(segment["group_start"], segment["group_stop"]))
        covered: set[int] = set()
        for index in passed:
            window = flattened[index]
            covered.update(range(window["group_start"], window["group_stop"]))
        uncovered_groups.extend(sorted(required.difference(covered)))
    all_groups = {
        index
        for segment in plan["planning"]["segments"]
        for index in range(segment["group_start"], segment["group_stop"])
    }
    uncovered_groups = sorted(set(uncovered_groups))
    trajectory_coverage_rate = 1.0 - len(uncovered_groups) / max(1, len(all_groups))

    output_dir = args.output_root / args.scene_id
    output_text = str(args.output_root)
    if "17train" in output_text:
        base_root = (
            root
            / "runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train"
        )
    elif "5val" in output_text:
        base_root = (
            root
            / "runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train"
        )
    else:
        raise ValueError("Cannot infer the verified base-window root")
    if not passed:
        # Some short/low-parallax trajectories cannot produce an additional
        # zplusm window that passes the same frozen geometry gate.  Preserve
        # the already verified corrected base package and record that this
        # scene obtained no expansion; never merge a failed window or relax a
        # threshold just to keep the batch moving.
        source_dir = base_root / args.scene_id
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Verified base package missing: {source_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        for source in source_dir.iterdir():
            destination = output_dir / source.name
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        run(
            [
                str(python),
                str(root / "scripts" / "select_ptv3_fixed_reference_camera.py"),
                "--scene-package",
                str(output_dir / "zplusm_scene_input.npz"),
                "--alignment",
                str(output_dir / "sim3_alignment.json"),
                "--provenance",
                str(output_dir / "provenance.json"),
                "--canonical-reference",
                str(source_dir / "fixed_reference.json"),
                "--max-points",
                str(args.max_points),
                "--output",
                str(output_dir / "fixed_reference.json"),
            ]
        )
        geometry_status = args.status.with_name(args.status.stem + "_geometry.json")
        run(
            [
                str(python),
                str(root / "scripts" / "evaluate_zplusm_pointcloud_geometry.py"),
                "--reconstruction-root",
                str(args.output_root),
                "--processed-root",
                str(args.processed_root),
                "--scene-id",
                args.scene_id,
                "--output",
                str(geometry_status),
            ]
        )
        geometry = json.loads(geometry_status.read_text())
        if geometry.get("status") != "passed":
            raise RuntimeError("Verified base fallback failed the frozen geometry gate")
        payload = {
            "schema": "nav3r-zplusm-multiwindow-finalize/v1",
            "status": "passed",
            "scene_id": args.scene_id,
            "tag": args.tag,
            "mode": "verified_base_window_fallback",
            "fallback_reason": "no_expansion_window_passed_frozen_geometry_gate",
            "passed_window_indices": [],
            "failed_windows": failed,
            "uncovered_distinct_position_groups": sorted(all_groups),
            "trajectory_position_coverage_rate": 0.0,
            "output_dir": str(output_dir),
            "geometry_status": str(geometry_status),
            "geometry_aggregate": geometry["aggregate"],
            "reference_depth_used_for_calibration": False,
            "point_level_registration_used": False,
            "canonical_navigation_reference_reused": True,
        }
        args.status.write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload))
        return

    merge_command = [
        str(python),
        str(root / "scripts" / "merge_calibrated_zplusm_windows.py"),
    ]
    merge_command.extend(
        ["--window-dir", str(base_root / args.scene_id)]
    )
    for index in passed:
        merge_command.extend(
            [
                "--window-dir",
                str(
                    root
                    / "runtime"
                    / "ptv3"
                    / "reconstructed_hm3d_multiwindow_calibrated"
                    / args.scene_id
                    / args.tag
                    / f"window_{index:03d}"
                    / args.scene_id
                ),
            ]
        )
    merge_command.extend(
        ["--output-dir", str(output_dir), "--max-points", str(args.max_points)]
    )
    run(merge_command)
    run(
        [
            str(python),
            str(root / "scripts" / "select_ptv3_fixed_reference_camera.py"),
            "--scene-package",
            str(output_dir / "zplusm_scene_input.npz"),
            "--alignment",
            str(output_dir / "sim3_alignment.json"),
            "--provenance",
            str(output_dir / "provenance.json"),
            "--canonical-reference",
            str(base_root / args.scene_id / "fixed_reference.json"),
            "--max-points",
            str(args.max_points),
            "--output",
            str(output_dir / "fixed_reference.json"),
        ]
    )
    geometry_status = args.status.with_name(
        args.status.stem + "_geometry.json"
    )
    run(
        [
            str(python),
            str(root / "scripts" / "evaluate_zplusm_pointcloud_geometry.py"),
            "--reconstruction-root",
            str(args.output_root),
            "--processed-root",
            str(args.processed_root),
            "--scene-id",
            args.scene_id,
            "--output",
            str(geometry_status),
        ]
    )
    geometry = json.loads(geometry_status.read_text())
    if geometry.get("status") != "passed":
        raise RuntimeError("Merged scene did not pass the frozen geometry gate")
    payload = {
        "schema": "nav3r-zplusm-multiwindow-finalize/v1",
        "status": "passed",
        "scene_id": args.scene_id,
        "tag": args.tag,
        "passed_window_indices": passed,
        "failed_windows": failed,
        "uncovered_distinct_position_groups": uncovered_groups,
        "trajectory_position_coverage_rate": trajectory_coverage_rate,
        "output_dir": str(output_dir),
        "geometry_status": str(geometry_status),
        "geometry_aggregate": geometry["aggregate"],
        "reference_depth_used_for_calibration": False,
        "point_level_registration_used": False,
        "canonical_navigation_reference_reused": True,
    }
    args.status.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
