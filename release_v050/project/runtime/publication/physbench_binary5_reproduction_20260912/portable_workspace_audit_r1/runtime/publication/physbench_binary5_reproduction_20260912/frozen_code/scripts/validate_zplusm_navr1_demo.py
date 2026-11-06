from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nav3r.visualization.zplusm_app import EXAMPLE_DIR, _run_zplusm_demo


def main() -> None:
    image_paths = sorted(
        str(path.resolve())
        for path in EXAMPLE_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )[:8]
    if len(image_paths) < 2:
        raise RuntimeError(f"Not enough example images in {EXAMPLE_DIR}")

    result = _run_zplusm_demo(
        uploaded_video=None,
        uploaded_files=image_paths,
        video_sample_fps=1.0,
        max_frames=8,
        device_name="cuda:0",
        mode="causal",
        conf_percentile=55.0,
        min_conf=1.5,
        max_export_points=200000,
        show_cam=True,
        stage1_pair_mode="adjacent",
        stage1_max_pairs=0,
        min_opacity=0.05,
        nav_instruction="从当前观察位置前往最后一帧相机所在位置",
        nav_goal_view=7,
    )
    viewer, glb_path, ply_path, stage1_path, bundle_files, plan_text, status = result
    if not glb_path:
        raise RuntimeError(f"Demo reconstruction failed:\n{status}")

    bundle = {Path(path).name: Path(path) for path in bundle_files}
    required = {
        "navr1_scene_input.npz",
        "navr1_scene_manifest.json",
        "navr1_navigation_plan.json",
    }
    missing = required - set(bundle)
    if missing:
        raise RuntimeError(f"Missing Nav-R1 bundle files: {sorted(missing)}")

    with np.load(bundle["navr1_scene_input.npz"]) as data:
        npz_shapes = {key: list(data[key].shape) for key in data.files}
        if not np.isfinite(data["point_cloud_normalized"]).all():
            raise RuntimeError("Normalized point cloud contains non-finite values")
        if data["images_uint8"].dtype != np.uint8:
            raise RuntimeError("images_uint8 has the wrong dtype")

    manifest = json.loads(
        bundle["navr1_scene_manifest.json"].read_text(encoding="utf-8")
    )
    plan = json.loads(
        bundle["navr1_navigation_plan.json"].read_text(encoding="utf-8")
    )
    if plan.get("is_navr1_policy_output") is not False:
        raise RuntimeError("Offline plan is incorrectly labelled as Nav-R1 policy output")
    actions = [step.get("action") for step in plan.get("actions", [])]
    if not actions or actions[-1] != "STOP":
        raise RuntimeError("Navigation plan does not end with STOP")

    summary = {
        "viewer_ready": bool(viewer),
        "glb": str(Path(glb_path).resolve()),
        "ply": str(Path(ply_path).resolve()) if ply_path else "",
        "stage1": str(Path(stage1_path).resolve()) if stage1_path else "",
        "bundle_files": [str(bundle[name].resolve()) for name in sorted(bundle)],
        "npz_shapes": npz_shapes,
        "instruction": manifest.get("instruction"),
        "action_count": len(actions),
        "actions": actions,
        "is_navr1_policy_output": plan["is_navr1_policy_output"],
        "plan_preview": plan_text,
        "status": status,
    }
    output = Path(glb_path).parent / "navr1_demo_validation.json"
    output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"VALIDATION_JSON={output.resolve()}")


if __name__ == "__main__":
    main()
