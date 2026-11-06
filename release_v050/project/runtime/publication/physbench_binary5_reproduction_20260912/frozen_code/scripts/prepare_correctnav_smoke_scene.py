#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from nav3r.visualization.app import _run_nav3r_full


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a real zplusm reconstruction package for CorrectNav smoke testing"
    )
    parser.add_argument(
        "--example-dir",
        type=Path,
        default=Path("examples/static_room"),
    )
    parser.add_argument(
        "--instruction",
        default="Walk forward through the room and stop before the obstacle.",
    )
    parser.add_argument("--max-frames", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    images = sorted(
        path
        for path in args.example_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[: int(args.max_frames)]
    result = _run_nav3r_full(
        uploaded_video=None,
        uploaded_files=[str(path) for path in images],
        video_sample_fps=1.0,
        device_name="cuda:0",
        nav3r_weights="20260723/model/model.safetensors",
        in_chans=6,
        mode="causal",
        prior_source="mvsplat",
        image_width=518,
        image_height=392,
        conf_percentile=50.0,
        min_conf=1e-5,
        max_export_points=2_000_000,
        show_cam=True,
        stage1_pair_mode="anchor_first",
        stage1_anchor_index=0,
        stage1_max_pairs=3,
        mvsplat_ckpt="20260723/dependencies/mvsplat/re10k.ckpt",
        mvsplat_encoder_cfg="20260723/dependencies/mvsplat/costvolume_re10k.yaml",
        mvsplat_width=256,
        mvsplat_height=256,
        min_opacity=0.2,
        max_points=120_000,
        outlier_quantile=0.99,
        max_frames=int(args.max_frames),
        hint_confidence_mode="mask_confidence",
        local_hint_fusion=True,
        local_hint_hidden_dim=64,
        nav_instruction=args.instruction,
        nav_goal_view=-1,
        prepare_navr1_package=True,
        prepare_correctnav_package=True,
    )
    viewer, glb_file, ply_file, stage1_file, status = result
    run_dir = str(Path(glb_file).parent) if glb_file else ""
    payload = {
        "status": status,
        "viewer": viewer,
        "glb": glb_file,
        "ply": ply_file,
        "stage1": stage1_file,
        "run_dir": run_dir,
        "correctnav_scene": (
            str(Path(run_dir) / "correctnav_scene_input.npz") if run_dir else ""
        ),
        "correctnav_manifest": (
            str(Path(run_dir) / "correctnav_scene_manifest.json") if run_dir else ""
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not glb_file:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
