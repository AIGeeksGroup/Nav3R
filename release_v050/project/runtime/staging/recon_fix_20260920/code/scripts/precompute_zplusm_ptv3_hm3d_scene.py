#!/usr/bin/env python3
"""Create a reproducible zplusm point package from one processed HM3D scene.

This script is intentionally single-scene and single-GPU.  It is used to
validate the reconstruction-to-PTv3 path before any supervised adapter run.
The input split and frame indices are written next to the copied package so a
benchmark scene can never be silently reused as a training scene.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The batch precompute calls only the reconstruction core.  Keep the remote
# training environment independent of Gradio, which is needed solely when the
# interactive web UI is constructed.
try:
    import gradio  # noqa: F401
except ModuleNotFoundError:
    gradio_stub = types.ModuleType("gradio")
    gradio_stub.Blocks = object
    sys.modules["gradio"] = gradio_stub

def uniformly_select(paths: list[Path], count: int) -> list[Path]:
    if not paths:
        raise FileNotFoundError("The HM3D scene contains no RGB frames")
    if count <= 0 or count >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, count).round().astype(int)
    return [paths[int(index)] for index in indices]


def select_geometry_path_frames(
    paths: list[Path],
    poses_c2w: np.ndarray,
    count: int,
    *,
    same_position_tolerance_m: float = 0.01,
    target_path_length_m: float = 1.75,
    max_step_m: float = 0.75,
) -> tuple[list[Path], dict[str, object]]:
    """Select consecutive distinct agent positions with view overlap.

    Processed HM3D sequences often contain several rotations at one position.
    Uniform sampling over a complete 100--400 frame trajectory creates
    multi-metre jumps that are unsuitable for an eight-view reconstruction.
    This selector first groups consecutive same-position views, then chooses a
    fixed-length consecutive position window using geometry only.  Within each
    position it chooses the view looking most nearly along the local path.
    """

    if len(paths) != len(poses_c2w):
        raise ValueError("Frame and pose counts differ")
    if count <= 0:
        raise ValueError("count must be positive")
    centers = np.asarray(poses_c2w, dtype=np.float64)[:, :3, 3]
    groups: list[list[int]] = []
    for index, center in enumerate(centers):
        if not groups:
            groups.append([index])
            continue
        group_center = centers[groups[-1]].mean(axis=0)
        if np.linalg.norm(center - group_center) <= same_position_tolerance_m:
            groups[-1].append(index)
        else:
            groups.append([index])
    if len(groups) < count:
        raise RuntimeError(
            f"Only {len(groups)} distinct consecutive positions; need {count}"
        )

    candidates = []
    for start in range(len(groups) - count + 1):
        block = groups[start : start + count]
        block_centers = np.stack([centers[group].mean(axis=0) for group in block])
        steps = np.linalg.norm(np.diff(block_centers, axis=0), axis=1)
        path_length = float(steps.sum())
        endpoint_span = float(np.linalg.norm(block_centers[-1] - block_centers[0]))
        maximum_step = float(steps.max(initial=0.0))
        if path_length < 0.25 or maximum_step > max_step_m:
            continue
        # Prefer a normal 7 x 0.25 m local navigation segment.  Endpoint span
        # is a secondary tie-breaker that discourages a pure rotate/backtrack
        # loop without using any task label or navigation outcome.
        score = abs(path_length - target_path_length_m) - 0.05 * endpoint_span
        candidates.append(
            (score, start, block, block_centers, path_length, endpoint_span, maximum_step)
        )
    if not candidates:
        raise RuntimeError("No geometry path window passes the local-step gate")
    _, start, block, block_centers, path_length, endpoint_span, maximum_step = min(
        candidates, key=lambda item: (item[0], item[1])
    )

    selected_indices = []
    for local_index, group in enumerate(block):
        if local_index + 1 < len(block):
            direction = block_centers[local_index + 1] - block_centers[local_index]
        else:
            direction = block_centers[local_index] - block_centers[local_index - 1]
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm <= 1.0e-9:
            selected_indices.append(group[0])
            continue
        direction = direction / direction_norm
        alignments = []
        for frame_index in group:
            # Habitat/OpenGL cameras look along local -Z.
            forward = -np.asarray(poses_c2w[frame_index], dtype=np.float64)[:3, 2]
            forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
            alignments.append(float(np.dot(forward, direction)))
        selected_indices.append(group[int(np.argmax(alignments))])

    metadata: dict[str, object] = {
        "mode": "geometry_path",
        "distinct_position_count": len(groups),
        "selected_position_start": start,
        "selected_frame_indices": selected_indices,
        "path_length_m": path_length,
        "endpoint_span_m": endpoint_span,
        "maximum_step_m": maximum_step,
        "same_position_tolerance_m": same_position_tolerance_m,
        "target_path_length_m": target_path_length_m,
        "max_step_gate_m": max_step_m,
        "uses_navigation_labels_or_metrics": False,
    }
    return [paths[index] for index in selected_indices], metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data/processed_hm3d"))
    parser.add_argument("--split", choices=("scans_train", "scans_test"), required=True)
    parser.add_argument("--scene-id", required=True, help="Raw HM3D id, without the hm3d- prefix")
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--run-mode", choices=("causal", "full"), default="causal")
    parser.add_argument("--prior-source", choices=("none", "mvsplat"), default="mvsplat")
    parser.add_argument(
        "--stage1-pair-mode",
        choices=("anchor_first", "adjacent", "all"),
        default="anchor_first",
    )
    parser.add_argument("--stage1-max-pairs", type=int, default=3)
    parser.add_argument(
        "--navr1-max-points",
        type=int,
        default=8192,
        help="Maximum reconstructed points retained in the NavR1/PTv3 package.",
    )
    parser.add_argument(
        "--frame-selection",
        choices=("uniform", "geometry_path", "explicit"),
        default="uniform",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        action="append",
        default=None,
        help=(
            "Explicit zero-based frame index; repeat for a geometry-only "
            "multi-window plan. Required when --frame-selection explicit."
        ),
    )
    parser.add_argument(
        "--instruction",
        default="Explore the scene and identify a safe next navigation target.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runtime/ptv3/reconstructed_hm3d"),
    )
    parser.add_argument(
        "--weights", type=Path, default=Path("20260723/model/model.safetensors")
    )
    parser.add_argument(
        "--alignment-manifest",
        type=Path,
        default=None,
        help="Required to authorize an adapter-training scene.",
    )
    parser.add_argument(
        "--mvsplat-checkpoint",
        type=Path,
        default=Path("20260723/dependencies/mvsplat/re10k.ckpt"),
    )
    parser.add_argument(
        "--mvsplat-config",
        type=Path,
        default=Path("20260723/dependencies/mvsplat/costvolume_re10k.yaml"),
    )
    args = parser.parse_args()

    allowed_for_adapter_training = False
    allowed_for_adapter_validation = False
    purpose = "ptv3_tensor_smoke_only"
    if args.alignment_manifest is not None:
        alignment = json.loads(args.alignment_manifest.read_text(encoding="utf-8"))
        if not alignment.get("leakage_check_passed"):
            raise RuntimeError("Alignment manifest did not pass its leakage check")
        if args.split != "scans_train":
            raise RuntimeError("Adapter training is restricted to scans_train")
        train_scenes = set(alignment.get("selected_train_scene_ids", []))
        validation_scenes = set(alignment.get("validation_scene_ids", []))
        if args.scene_id in train_scenes:
            allowed_for_adapter_training = True
            purpose = "frozen_ptv3_mtu3d_adapter_training"
        elif args.scene_id in validation_scenes:
            allowed_for_adapter_validation = True
            purpose = "frozen_ptv3_mtu3d_adapter_validation"
        else:
            raise RuntimeError(
                f"Scene {args.scene_id} is not authorized by the alignment manifest"
            )

    scene_root = args.data_root / args.split / f"hm3d-{args.scene_id}"
    color_root = scene_root / "color"
    frames = sorted(color_root.glob("*.png")) + sorted(color_root.glob("*.jpg"))
    if args.frame_selection == "explicit":
        indices = list(args.frame_index or [])
        if not indices:
            raise ValueError("--frame-selection explicit requires --frame-index")
        if len(indices) != len(set(indices)):
            raise ValueError("Explicit frame indices must be distinct")
        if any(index < 0 or index >= len(frames) for index in indices):
            raise IndexError("Explicit frame index is outside the scene sequence")
        if len(indices) > args.max_frames:
            raise ValueError("Explicit frame count exceeds --max-frames")
        selected = [frames[index] for index in indices]
        frame_selection = {
            "mode": "explicit_geometry_window",
            "selected_frame_indices": indices,
            "uses_navigation_labels_or_metrics": False,
        }
    elif args.frame_selection == "geometry_path":
        all_camera_files = [scene_root / "cam" / f"{path.stem}.npz" for path in frames]
        missing_all_cameras = [str(path) for path in all_camera_files if not path.is_file()]
        if missing_all_cameras:
            raise FileNotFoundError(
                f"Missing synchronized camera files: {missing_all_cameras[:8]}"
            )
        all_poses = []
        for camera_file in all_camera_files:
            with np.load(camera_file, allow_pickle=False) as camera:
                all_poses.append(np.asarray(camera["pose"], dtype=np.float64))
        selected, frame_selection = select_geometry_path_frames(
            frames, np.stack(all_poses), args.max_frames
        )
    else:
        selected = uniformly_select(frames, args.max_frames)
        frame_selection = {
            "mode": "uniform_full_sequence",
            "selected_frame_indices": [frames.index(path) for path in selected],
            "uses_navigation_labels_or_metrics": False,
        }
    selected_camera_files = [
        scene_root / "cam" / f"{path.stem}.npz" for path in selected
    ]
    missing_cameras = [str(path) for path in selected_camera_files if not path.is_file()]
    if missing_cameras:
        raise FileNotFoundError(f"Missing synchronized camera files: {missing_cameras}")
    with np.load(selected_camera_files[-1], allow_pickle=False) as camera_file:
        source_current_pose_c2w = np.asarray(camera_file["pose"], dtype=np.float32)

    # Keep pure frame-selection helpers importable in CPU-only test
    # environments that intentionally do not install model dependencies.
    from nav3r.visualization.app import _run_nav3r_full

    result = _run_nav3r_full(
        uploaded_video=None,
        uploaded_files=[str(path) for path in selected],
        video_sample_fps=1.0,
        device_name="cuda:0",
        nav3r_weights=str(args.weights),
        in_chans=6,
        mode=args.run_mode,
        prior_source=args.prior_source,
        image_width=518,
        image_height=392,
        conf_percentile=50.0,
        min_conf=1e-5,
        max_export_points=2_000_000,
        show_cam=True,
        stage1_pair_mode=args.stage1_pair_mode,
        stage1_anchor_index=0,
        stage1_max_pairs=args.stage1_max_pairs,
        mvsplat_ckpt=str(args.mvsplat_checkpoint),
        mvsplat_encoder_cfg=str(args.mvsplat_config),
        mvsplat_width=256,
        mvsplat_height=256,
        min_opacity=0.2,
        max_points=120_000,
        outlier_quantile=0.99,
        max_frames=len(selected),
        hint_confidence_mode="mask_confidence",
        local_hint_fusion=True,
        local_hint_hidden_dim=64,
        nav_instruction=args.instruction,
        nav_goal_view=-1,
        prepare_navr1_package=True,
        prepare_correctnav_package=False,
        export_glb=False,
        export_ply=False,
        navr1_max_points=args.navr1_max_points,
    )
    _, glb_file, reconstruction_ply, _, status = result
    artifact_file = glb_file or reconstruction_ply
    if not artifact_file:
        raise RuntimeError(f"zplusm reconstruction failed: {status}")
    run_root = Path(artifact_file).parent
    package_source = run_root / "navr1_scene_input.npz"
    navr1_manifest_source = run_root / "navr1_scene_manifest.json"
    if not package_source.is_file():
        raise FileNotFoundError(package_source)

    output = args.output_root / args.split / args.scene_id
    output.mkdir(parents=True, exist_ok=True)
    package_target = output / "zplusm_scene_input.npz"
    shutil.copy2(package_source, package_target)
    if navr1_manifest_source.is_file():
        shutil.copy2(navr1_manifest_source, output / "zplusm_source_manifest.json")

    provenance = {
        "schema": "nav3r-zplusm-hm3d-ptv3-source/v1",
        "purpose": purpose,
        "allowed_for_adapter_training": allowed_for_adapter_training,
        "allowed_for_adapter_validation": allowed_for_adapter_validation,
        "split": args.split,
        "scene_id": args.scene_id,
        "selected_frame_names": [path.name for path in selected],
        "frame_selection": frame_selection,
        "selected_camera_files": [str(path.resolve()) for path in selected_camera_files],
        "source_current_pose_c2w_opengl": source_current_pose_c2w.tolist(),
        "alignment_frame": "current_agent_metric_x_right_y_forward_z_up",
        "source_scene_root": str(scene_root.resolve()),
        "zplusm_run_root": str(run_root.resolve()),
        "package": str(package_target.resolve()),
        "status": status,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
