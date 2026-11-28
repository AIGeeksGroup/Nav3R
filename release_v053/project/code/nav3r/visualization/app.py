from __future__ import annotations

import argparse
import cv2
import gc
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import gradio as gr
except ImportError:  # headless reconstruction workers do not need the web UI
    gr = None  # type: ignore[assignment]
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stream3r.models.components.utils.pose_enc import pose_encoding_to_extri_intri
from nav3r.integration.correctnav_bridge import prepare_correctnav_scene_package
from nav3r.integration.navr1_bridge import prepare_navr1_scene_package
from nav3r.stream_session import StreamSession

from nav3r.visualization.utils import (
    build_pairs,
    build_synthetic_cameras,
    estimate_cameras_with_stream3r,
    extract_colored_points_from_predictions,
    get_mvsplat_bridge,
    get_stream3r_model,
    load_images_as_tensor,
    make_run_dir,
    merge_sparse_points,
    predictions_to_export_dict,
    resolve_uploaded_image_paths,
    save_point_cloud_glb,
    save_point_cloud_ply,
    sparse_points_to_hints,
    weights_to_colors01,
)

DEFAULT_STAGE1_CKPT = os.getenv(
    "NAV3R_MVSPLAT_CHECKPOINT",
    "20260723/dependencies/mvsplat/re10k.ckpt",
)
DEFAULT_STAGE1_CFG = os.getenv(
    "NAV3R_MVSPLAT_CONFIG",
    "20260723/dependencies/mvsplat/costvolume_re10k.yaml",
)
DEFAULT_NAV3R_WEIGHTS = os.getenv(
    "NAV3R_ZPLUSM_WEIGHTS",
    "20260723/model/model.safetensors",
)
DEFAULT_NAV3R_MODEL_CONFIG = os.getenv(
    "NAV3R_ZPLUSM_CONFIG",
    "20260723/model/model_config.json",
)
DEFAULT_STREAM3R_BOOTSTRAP = os.getenv(
    "NAV3R_STREAM3R_BOOTSTRAP",
    DEFAULT_NAV3R_WEIGHTS,
)

APP_RUN_DIR = REPO_ROOT / "nav3r" / "visualization" / "runs"
APP_RUN_DIR.mkdir(parents=True, exist_ok=True)
STREAM3R_PATCH_SIZE = 14
ZPLUSM_WEIGHTS_SHA256 = "68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1"


def _resolve_repo_path(path_str: str) -> str:
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    return str(p.resolve())


def _device_from_str(device_name: str) -> torch.device:
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def _resolve_uploaded_video_path(uploaded_video: object) -> Optional[str]:
    if uploaded_video is None:
        return None
    if isinstance(uploaded_video, dict):
        path = uploaded_video.get("name")
        return str(path) if path else None
    return str(uploaded_video)


def _extract_video_frames(
    video_path: str,
    output_dir: Path,
    sample_fps: float,
    start_idx: int = 0,
) -> List[str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not (native_fps > 0):
        native_fps = 30.0
    target_fps = max(float(sample_fps), 0.1)
    frame_step = max(int(round(native_fps / target_fps)), 1)

    frame_paths: List[str] = []
    frame_id = 0
    save_id = int(start_idx)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % frame_step == 0:
            out_path = output_dir / f"video_{save_id:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            frame_paths.append(str(out_path.resolve()))
            save_id += 1
        frame_id += 1

    cap.release()
    return frame_paths


def _collect_input_images(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    run_prefix: str,
    video_sample_fps: float,
) -> Tuple[List[str], Path, int, int]:
    run_dir = make_run_dir(str(APP_RUN_DIR), run_prefix)
    input_dir = run_dir / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    copied_paths: List[str] = []
    image_paths = resolve_uploaded_image_paths(uploaded_files)
    image_count = 0
    frame_count = 0

    for idx, src in enumerate(image_paths):
        src_path = Path(src)
        suffix = src_path.suffix.lower() if src_path.suffix else ".jpg"
        dst_path = input_dir / f"image_{idx:06d}{suffix}"
        shutil.copy2(str(src_path), str(dst_path))
        copied_paths.append(str(dst_path.resolve()))
        image_count += 1

    video_path = _resolve_uploaded_video_path(uploaded_video)
    if video_path:
        frames = _extract_video_frames(
            video_path=video_path,
            output_dir=input_dir,
            sample_fps=float(video_sample_fps),
            start_idx=len(copied_paths),
        )
        copied_paths.extend(frames)
        frame_count += len(frames)

    copied_paths = sorted(copied_paths)
    return copied_paths, run_dir, image_count, frame_count


def _uniformly_limit_image_paths(image_paths: Sequence[str], max_frames: int) -> List[str]:
    paths = list(image_paths)
    limit = int(max_frames)
    if limit <= 0 or len(paths) <= limit:
        return paths
    if limit < 2:
        raise ValueError("max_frames must be 0 (unlimited) or at least 2.")
    last = len(paths) - 1
    indices = [round(i * last / (limit - 1)) for i in range(limit)]
    return [paths[i] for i in indices]


def _preview_uploads(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    video_sample_fps: float,
) -> Tuple[List[str], str]:
    try:
        image_paths, run_dir, image_count, frame_count = _collect_input_images(
            uploaded_video=uploaded_video,
            uploaded_files=uploaded_files,
            run_prefix="preview",
            video_sample_fps=float(video_sample_fps),
        )
        if len(image_paths) == 0:
            return [], "No valid image/video input found."
        msg = (
            f"Prepared {len(image_paths)} frame(s): "
            f"{image_count} uploaded image(s), {frame_count} video frame(s). "
            f"Cached at: {run_dir}"
        )
        return image_paths, msg
    except Exception as exc:
        return [], f"Preview failed: {exc}"


def _cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def _align_resolution_for_stream3r(width: int, height: int) -> Tuple[int, int]:
    """Align resolution to Stream3R patch size constraints (multiples of 14)."""
    w = max(int(width), STREAM3R_PATCH_SIZE)
    h = max(int(height), STREAM3R_PATCH_SIZE)
    w_aligned = max((w // STREAM3R_PATCH_SIZE) * STREAM3R_PATCH_SIZE, STREAM3R_PATCH_SIZE)
    h_aligned = max((h // STREAM3R_PATCH_SIZE) * STREAM3R_PATCH_SIZE, STREAM3R_PATCH_SIZE)
    return w_aligned, h_aligned


@torch.no_grad()
def _forward_stream3r(
    model: torch.nn.Module,
    b_images: torch.Tensor,
    mode: str,
    depth_hints: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Memory-efficient forward for long sequences using StreamSession KV cache."""
    if mode not in ("causal", "window"):
        return model(b_images, depth_hints=depth_hints, mode=mode)

    session = StreamSession(model, mode=mode)
    preds = None
    seq_len = b_images.shape[1]
    for i in range(seq_len):
        image_i = b_images[:, i : i + 1]
        hint_i = None if depth_hints is None else depth_hints[:, i : i + 1]
        if hint_i is None:
            preds = session.forward_stream(image_i)
        else:
            preds = session.forward_stream(image_i, depth_hints=hint_i)

    session.clear()
    if preds is None:
        raise RuntimeError("Empty predictions from StreamSession")
    return preds


@torch.no_grad()
def _run_stage1_mvsplat(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    video_sample_fps: float,
    device_name: str,
    mvsplat_ckpt: str,
    mvsplat_encoder_cfg: str,
    image_width: int,
    image_height: int,
    mvsplat_width: int,
    mvsplat_height: int,
    pair_mode: str,
    anchor_index: int,
    max_pairs: int,
    camera_source: str,
    bootstrap_weights: str,
    baseline: float,
    min_opacity: float,
    max_points: int,
    outlier_quantile: float,
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    try:
        image_paths, run_dir, image_count, frame_count = _collect_input_images(
            uploaded_video=uploaded_video,
            uploaded_files=uploaded_files,
            run_prefix="stage1",
            video_sample_fps=float(video_sample_fps),
        )
        if len(image_paths) < 2:
            return None, None, None, "Need at least 2 frames (images and/or extracted video frames)."

        device = _device_from_str(device_name)

        req_w = int(image_width)
        req_h = int(image_height)
        if camera_source == "stream3r_bootstrap":
            load_w, load_h = _align_resolution_for_stream3r(req_w, req_h)
        else:
            load_w, load_h = req_w, req_h

        images = load_images_as_tensor(
            image_paths=image_paths,
            resolution_wh=(load_w, load_h),
            device=device,
        )
        seq_len = images.shape[0]
        image_hw = tuple(images.shape[-2:])

        if camera_source == "stream3r_bootstrap":
            boot_path = _resolve_repo_path(bootstrap_weights)
            if not Path(boot_path).exists():
                return None, None, None, f"Bootstrap weights not found: {boot_path}"
            pose_c2w, intrinsics, _ = estimate_cameras_with_stream3r(
                images_schw=images,
                bootstrap_weights=boot_path,
                device=device,
                mode="causal",
            )
            camera_msg = "camera_source=stream3r_bootstrap"
        else:
            pose_c2w, intrinsics = build_synthetic_cameras(
                seq_len=seq_len,
                image_hw=image_hw,
                device=device,
                baseline=float(baseline),
            )
            camera_msg = f"camera_source=synthetic(baseline={baseline:.4f})"

        pairs = build_pairs(
            seq_len=seq_len,
            pair_mode=pair_mode,
            anchor_index=int(anchor_index),
            max_pairs=int(max_pairs),
        )
        requested_pair_count = len(pairs)
        stage1_pair_limit = 96
        pair_limit_note = ""
        if requested_pair_count > stage1_pair_limit:
            pairs = pairs[:stage1_pair_limit]
            pair_limit_note = (
                f" pair count truncated {requested_pair_count}->{len(pairs)} "
                f"for memory safety."
            )

        bridge = get_mvsplat_bridge(
            checkpoint_path=_resolve_repo_path(mvsplat_ckpt),
            encoder_cfg_path=_resolve_repo_path(mvsplat_encoder_cfg),
            device=device,
        )

        points_list = []
        weights_list = []
        pair_stats = []
        for pair_id, (i, j) in enumerate(pairs):
            prior = bridge.infer_sparse_prior(
                image0=images[i],
                image1=images[j],
                pose0_c2w=pose_c2w[i],
                pose1_c2w=pose_c2w[j],
                k0_pixel=intrinsics[i],
                k1_pixel=intrinsics[j],
                mvs_image_hw=(int(mvsplat_height), int(mvsplat_width)),
                min_opacity=float(min_opacity),
                max_points=int(max_points),
            )
            points = prior["points_world"].detach().float()
            weights = prior["point_weights"].detach().float()
            points_list.append(points)
            weights_list.append(weights)
            pair_stats.append(
                {
                    "pair_id": pair_id,
                    "indices": [int(i), int(j)],
                    "num_points": int(points.shape[0]),
                    "images": [Path(image_paths[i]).name, Path(image_paths[j]).name],
                }
            )

        merged_points, merged_weights = merge_sparse_points(
            points_list=points_list,
            weights_list=weights_list,
            min_weight=float(min_opacity),
            outlier_quantile=float(outlier_quantile),
            max_points=int(max_points),
        )
        if merged_points.shape[0] == 0:
            return None, None, None, "Reconstruction returned an empty sparse cloud."

        colors01 = weights_to_colors01(merged_weights, merged_points.shape[0])
        pts_np = merged_points.detach().cpu().numpy()

        glb_path = save_point_cloud_glb(
            points=pts_np,
            colors_01=colors01,
            out_path=str(run_dir / "stage1_sparse.glb"),
        )
        ply_path = save_point_cloud_ply(
            points=pts_np,
            colors_01=colors01,
            out_path=str(run_dir / "stage1_sparse.ply"),
        )
        summary = {
            "num_images": seq_len,
            "uploaded_images": int(image_count),
            "video_frames": int(frame_count),
            "requested_pairs": int(requested_pair_count),
            "used_pairs": int(len(pair_stats)),
            "pair_limit": int(stage1_pair_limit),
            "pairs": pair_stats,
            "merged_points": int(merged_points.shape[0]),
            "camera_source": camera_msg,
            "requested_image_resolution_wh": [req_w, req_h],
            "actual_image_resolution_wh": [load_w, load_h],
            "mvsplat_resolution_wh": [int(mvsplat_width), int(mvsplat_height)],
        }
        summary_path = run_dir / "summary_stage1.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        resize_msg = ""
        if (load_w, load_h) != (req_w, req_h):
            resize_msg = (
                f" stream3r_bootstrap requires multiples of {STREAM3R_PATCH_SIZE}; "
                f"input resized {req_w}x{req_h}->{load_w}x{load_h}."
            )

        msg = (
            f"Stage-1 done. frames={seq_len} (images={image_count}, video_frames={frame_count}), "
            f"pairs={len(pairs)}, "
            f"merged_points={merged_points.shape[0]}. "
            f"Saved to: {run_dir}.{resize_msg}{pair_limit_note}"
        )
        return glb_path, glb_path, ply_path, msg
    except Exception as exc:
        return None, None, None, f"Stage-1 failed: {exc}"
    finally:
        _cleanup_cuda()


@torch.no_grad()
def _run_nav3r_full(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    video_sample_fps: float,
    device_name: str,
    nav3r_weights: str,
    in_chans: int,
    mode: str,
    prior_source: str,
    image_width: int,
    image_height: int,
    conf_percentile: float,
    min_conf: float,
    max_export_points: int,
    show_cam: bool,
    stage1_pair_mode: str,
    stage1_anchor_index: int,
    stage1_max_pairs: int,
    mvsplat_ckpt: str,
    mvsplat_encoder_cfg: str,
    mvsplat_width: int,
    mvsplat_height: int,
    min_opacity: float,
    max_points: int,
    outlier_quantile: float,
    max_frames: int = 8,
    hint_confidence_mode: str = "mask_confidence",
    local_hint_fusion: bool = True,
    local_hint_hidden_dim: int = 64,
    nav_instruction: str = "",
    nav_goal_view: int = -1,
    prepare_navr1_package: bool = True,
    prepare_correctnav_package: bool = True,
    export_glb: bool = True,
    export_ply: bool = True,
    navr1_max_points: int = 8192,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], str]:
    try:
        image_paths, run_dir, image_count, frame_count = _collect_input_images(
            uploaded_video=uploaded_video,
            uploaded_files=uploaded_files,
            run_prefix="nav3r",
            video_sample_fps=float(video_sample_fps),
        )
        input_frame_count = len(image_paths)
        image_paths = _uniformly_limit_image_paths(image_paths, int(max_frames))
        if len(image_paths) < 2:
            return None, None, None, None, "Need at least 2 frames (images and/or extracted video frames)."

        device = _device_from_str(device_name)
        weights_path = _resolve_repo_path(nav3r_weights)
        if not Path(weights_path).exists():
            return None, None, None, None, f"Nav3R weights not found: {weights_path}"

        req_w = int(image_width)
        req_h = int(image_height)
        load_w, load_h = _align_resolution_for_stream3r(req_w, req_h)

        images = load_images_as_tensor(
            image_paths=image_paths,
            resolution_wh=(load_w, load_h),
            device=device,
        )
        b_images = images.unsqueeze(0)
        seq_len = images.shape[0]
        image_hw = tuple(images.shape[-2:])
        run_mode = mode
        mode_note = ""
        if mode == "full" and seq_len > 64:
            run_mode = "causal"
            mode_note = (
                f" requested mode='full' on {seq_len} frames is memory-heavy; "
                "switched to 'causal'."
            )

        model, load_msg, prefix = get_stream3r_model(
            weights_path=weights_path,
            in_chans=int(in_chans),
            device=device,
            strict=False,
            local_hint_fusion=bool(local_hint_fusion and int(in_chans) > 3),
            local_hint_hidden_dim=int(local_hint_hidden_dim),
            pose_uncertainty_fusion=False,
            pose_uncertainty_mass_preserving=False,
        )

        first_predictions = _forward_stream3r(
            model=model,
            b_images=b_images,
            mode=run_mode,
        )

        stage1_sparse_ply: Optional[str] = None
        hint_coverage = 0.0
        depth_hints = None
        stage1_requested_pairs = 0
        stage1_used_pairs = 0
        pair_limit_note = ""

        if prior_source == "mvsplat" and in_chans > 3:
            extr_w2c_3x4, intrinsics = pose_encoding_to_extri_intri(
                first_predictions["pose_enc"],
                image_size_hw=image_hw,
            )
            extr_w2c = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(seq_len, 1, 1)
            extr_w2c[:, :3, :4] = extr_w2c_3x4[0].float()
            poses_c2w = torch.linalg.inv(extr_w2c)
            intrinsics_s = intrinsics[0].float()

            bridge = get_mvsplat_bridge(
                checkpoint_path=_resolve_repo_path(mvsplat_ckpt),
                encoder_cfg_path=_resolve_repo_path(mvsplat_encoder_cfg),
                device=device,
            )
            pairs = build_pairs(
                seq_len=seq_len,
                pair_mode=stage1_pair_mode,
                anchor_index=int(stage1_anchor_index),
                max_pairs=int(stage1_max_pairs),
            )
            stage1_requested_pairs = len(pairs)
            stage1_pair_limit = 64
            if stage1_requested_pairs > stage1_pair_limit:
                pairs = pairs[:stage1_pair_limit]
                pair_limit_note = (
                    f" stage1 pairs truncated {stage1_requested_pairs}->{len(pairs)} "
                    f"for memory safety."
                )
            stage1_used_pairs = len(pairs)

            points_list = []
            weights_list = []
            for i, j in pairs:
                prior = bridge.infer_sparse_prior(
                    image0=images[i],
                    image1=images[j],
                    pose0_c2w=poses_c2w[i],
                    pose1_c2w=poses_c2w[j],
                    k0_pixel=intrinsics_s[i],
                    k1_pixel=intrinsics_s[j],
                    mvs_image_hw=(int(mvsplat_height), int(mvsplat_width)),
                    min_opacity=float(min_opacity),
                    max_points=int(max_points),
                )
                points_list.append(prior["points_world"].detach().float())
                weights_list.append(prior["point_weights"].detach().float())

            sparse_points, sparse_weights = merge_sparse_points(
                points_list=points_list,
                weights_list=weights_list,
                min_weight=float(min_opacity),
                outlier_quantile=float(outlier_quantile),
                max_points=int(max_points),
            )
            if sparse_points.shape[0] > 0:
                sparse_colors = weights_to_colors01(sparse_weights, sparse_points.shape[0])
                if export_ply:
                    stage1_sparse_ply = save_point_cloud_ply(
                        points=sparse_points.detach().cpu().numpy(),
                        colors_01=sparse_colors,
                        out_path=str(run_dir / "stage1_sparse.ply"),
                    )
                depth_hints, hint_coverage = sparse_points_to_hints(
                    sparse_points=sparse_points,
                    point_weights=sparse_weights,
                    poses_c2w=poses_c2w,
                    intrinsics=intrinsics_s,
                    image_hw=image_hw,
                    in_chans=int(in_chans),
                    min_weight=float(min_opacity),
                    hint_confidence_mode=hint_confidence_mode,
                )
                if depth_hints is not None:
                    depth_hints = depth_hints.to(device=device, dtype=b_images.dtype)

        if depth_hints is not None:
            del first_predictions
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            final_predictions = _forward_stream3r(
                model=model,
                b_images=b_images,
                mode=run_mode,
                depth_hints=depth_hints,
            )
        else:
            final_predictions = first_predictions

        export_dict = predictions_to_export_dict(
            predictions=final_predictions,
            image_hw=image_hw,
        )

        recon_glb_path: Optional[str] = None
        if export_glb:
            # GLB export is a visualization-only dependency. Import lazily so
            # headless L40S preprocessing does not need trimesh/Gradio packages.
            from stream3r.utils.visual_utils import predictions_to_glb

            glb_scene = predictions_to_glb(
                export_dict,
                conf_thres=float(conf_percentile),
                filter_by_frames="All",
                mask_black_bg=False,
                mask_white_bg=False,
                show_cam=bool(show_cam),
                mask_sky=False,
                target_dir=str(run_dir),
                prediction_mode="Predicted Pointmap",
            )
            recon_glb_path = str((run_dir / "nav3r_reconstruction.glb").resolve())
            glb_scene.export(file_obj=recon_glb_path)

        points_np, colors_np, export_stats = extract_colored_points_from_predictions(
            export_dict,
            conf_percentile=float(conf_percentile),
            min_conf=float(min_conf),
            max_points=int(max_export_points),
        )
        if points_np.shape[0] == 0:
            return recon_glb_path, recon_glb_path, None, stage1_sparse_ply, (
                "Nav3R ran successfully but exported point cloud is empty after filtering."
            )
        recon_ply_path: Optional[str] = None
        if export_ply:
            recon_ply_path = save_point_cloud_ply(
                points=points_np,
                colors_01=colors_np,
                out_path=str(run_dir / "nav3r_reconstruction.ply"),
            )

        navr1_artifacts: Dict[str, str] = {}
        if prepare_navr1_package:
            navr1_artifacts = prepare_navr1_scene_package(
                export_dict=export_dict,
                output_dir=str(run_dir),
                instruction=nav_instruction,
                max_points=int(navr1_max_points),
                max_views=8,
                image_size=224,
                start_view=0,
                goal_view=int(nav_goal_view),
                zplusm_weights_sha256=ZPLUSM_WEIGHTS_SHA256,
            )
        correctnav_artifacts: Dict[str, str] = {}
        if prepare_correctnav_package:
            correctnav_artifacts = prepare_correctnav_scene_package(
                export_dict=export_dict,
                output_dir=str(run_dir),
                instruction=nav_instruction,
                max_views=12,
                image_size=384,
                zplusm_weights_sha256=ZPLUSM_WEIGHTS_SHA256,
            )

        summary = {
            "num_images": int(seq_len),
            "input_frames_before_limit": int(input_frame_count),
            "max_frames": int(max_frames),
            "uploaded_images": int(image_count),
            "video_frames": int(frame_count),
            "prior_source": prior_source,
            "hint_confidence_mode": hint_confidence_mode,
            "hint_coverage": float(hint_coverage),
            "local_hint_fusion": bool(local_hint_fusion),
            "local_hint_hidden_dim": int(local_hint_hidden_dim),
            "load_prefix": prefix,
            "missing_keys": len(load_msg.missing_keys),
            "unexpected_keys": len(load_msg.unexpected_keys),
            "requested_mode": mode,
            "actual_mode": run_mode,
            "stage1_requested_pairs": int(stage1_requested_pairs),
            "stage1_used_pairs": int(stage1_used_pairs),
            "export_stats": export_stats,
            "show_cam": bool(show_cam),
            "requested_image_resolution_wh": [req_w, req_h],
            "actual_image_resolution_wh": [load_w, load_h],
            "stage1_resolution_wh": [int(mvsplat_width), int(mvsplat_height)],
            "camera_policy": "estimated_from_first_pass",
            "official_metric_compatible": False,
            "official_metric_note": (
                "The delivered Raw Acc/Raw Completeness evaluation uses input_both "
                "ground-truth cameras. This interactive demo estimates cameras from "
                "the uploaded images, so its visual output is not directly comparable."
            ),
            "navr1_bridge": {
                "enabled": bool(prepare_navr1_package),
                "instruction": nav_instruction,
                "goal_view": int(nav_goal_view),
                "artifacts": navr1_artifacts,
                "semantic_policy_executed": False,
                "note": (
                    "The public Nav-R1 checkpoint must be structurally verified before "
                    "semantic policy inference. The generated offline plan only validates "
                    "the geometry-to-action contract."
                ),
            },
            "correctnav_bridge": {
                "enabled": bool(prepare_correctnav_package),
                "instruction": nav_instruction,
                "artifacts": correctnav_artifacts,
                "semantic_policy_executed": False,
                "execution_policy": "one_action_then_reobserve_and_reconstruct",
                "note": (
                    "CorrectNav consumes the RGB history and instruction. zplusm "
                    "geometry is used as a confidence/clearance gate for the first "
                    "action; the point cloud is not injected into the language model."
                ),
            },
        }
        summary_path = run_dir / "summary_nav3r.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        resize_msg = ""
        if (load_w, load_h) != (req_w, req_h):
            resize_msg = (
                f" input resized {req_w}x{req_h}->{load_w}x{load_h} "
                f"(multiple of {STREAM3R_PATCH_SIZE} required)."
            )

        msg = (
            f"Nav3R done. frames={seq_len}/{input_frame_count} selected "
            f"(images={image_count}, video_frames={frame_count}), "
            f"mode={run_mode}, "
            f"prior={prior_source}, stage1_pairs={stage1_used_pairs}, "
            f"hint_coverage={hint_coverage:.4f}, export_points={int(export_stats['points_kept'])}. "
            f"weights=zplusm, hint_channels=depth+mask+confidence. "
            f"navr1_bridge={'ready' if navr1_artifacts else 'disabled'}. "
            f"correctnav_bridge={'ready' if correctnav_artifacts else 'disabled'}. "
            f"Saved to: {run_dir}.{resize_msg}{mode_note}{pair_limit_note}"
        )
        headless_artifact = navr1_artifacts.get("package")
        return (
            recon_glb_path,
            recon_glb_path,
            recon_ply_path or headless_artifact,
            stage1_sparse_ply,
            msg,
        )
    except Exception as exc:
        return None, None, None, None, f"Nav3R failed: {exc}"
    finally:
        _cleanup_cuda()


def _build_app() -> gr.Blocks:
    if gr is None:
        raise RuntimeError(
            "Gradio is required only for the interactive UI. Install it in the "
            "UI environment; headless _run_nav3r_full does not require it."
        )
    theme = gr.themes.Ocean()
    theme.set(
        checkbox_label_background_fill_selected="*button_primary_background_fill",
        checkbox_label_text_color_selected="*button_primary_text_color",
    )

    css = """
    .gradio-container {
        max-width: 1780px !important;
    }

    .nav3r-title h1 {
        font-size: 2.0rem !important;
        margin-bottom: 0.35rem !important;
    }
    .nav3r-links p {
        font-size: 1.0rem !important;
        font-weight: 600;
        margin-bottom: 0.25rem !important;
    }
    .nav3r-intro p {
        font-size: 0.98rem !important;
        line-height: 1.55 !important;
    }
    .nav3r-section h3 {
        margin-top: 0.2rem !important;
    }
    .nav3r-log textarea {
        font-family: Consolas, Menlo, monospace;
        font-size: 13px !important;
    }
    """

    gpu_choices = [f"cuda:{i}" for i in range(8)] + ["cpu"]
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    with gr.Blocks(title="Nav3R Visualization", theme=theme, css=css) as demo:
        gr.Markdown(
            "# Nav3R: Streaming Scene Reconstruction for Embodied Understanding and Navigation",
            elem_classes=["nav3r-title"],
        )
        gr.Markdown(
            "[GitHub Repository](https://github.com/AIGeeksGroup/Nav3R) | "
            "[Base STream3R Demo](https://github.com/NIRVANALAN/STream3R)",
            elem_classes=["nav3r-links"],
        )
        gr.Markdown(
            "Upload **images, video, or mixed inputs** to run either:\n"
            "1. **Stage-1 MVSplat Sparse Prior** for sparse geometric anchors\n"
            "2. **Nav3R Full Two-Stage Reconstruction** for final scene completion\n\n"
            "Use `Preview Uploads` first, then run reconstruction. "
            "Stream3R-based stages auto-align image resolution to multiples of 14.",
            elem_classes=["nav3r-intro"],
        )

        with gr.Tabs():
            with gr.Tab("Stage1 MVSplat Sparse Prior"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### Inputs", elem_classes=["nav3r-section"])
                        stage1_video = gr.Video(label="Input Video (optional)")
                        stage1_upload = gr.Files(
                            label="Input Images (optional)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        stage1_gallery = gr.Gallery(
                            label="Preview Frames",
                            columns=6,
                            height=220,
                            show_download_button=True,
                            object_fit="contain",
                        )

                        with gr.Row():
                            stage1_preview_btn = gr.Button("Preview Uploads")
                            stage1_run_btn = gr.Button("Reconstruct Stage-1", variant="primary")

                        stage1_log = gr.Textbox(
                            label="Log",
                            lines=5,
                            elem_classes=["nav3r-log"],
                            value="Ready. Upload inputs and click Preview Uploads.",
                        )

                    with gr.Column(scale=3):
                        gr.Markdown("### Stage-1 Sparse Reconstruction", elem_classes=["nav3r-section"])
                        stage1_viewer = gr.Model3D(label="Stage-1 Sparse Cloud", height=720)
                        with gr.Row():
                            stage1_glb_file = gr.File(label="Download GLB")
                            stage1_ply_file = gr.File(label="Download PLY")
                        gr.ClearButton(
                            [
                                stage1_video,
                                stage1_upload,
                                stage1_gallery,
                                stage1_viewer,
                                stage1_glb_file,
                                stage1_ply_file,
                                stage1_log,
                            ],
                            value="Clear Stage-1",
                        )

                with gr.Accordion("Stage-1 Settings", open=False):
                    with gr.Row():
                        stage1_device = gr.Dropdown(
                            choices=gpu_choices,
                            value=default_device,
                            label="Device",
                        )
                        stage1_sample_fps = gr.Number(value=1.0, label="Video Sampling FPS")
                        stage1_camera_source = gr.Dropdown(
                            choices=["stream3r_bootstrap", "synthetic"],
                            value="stream3r_bootstrap",
                            label="Camera Source",
                        )
                    with gr.Row():
                        stage1_bootstrap_weights = gr.Textbox(
                            value=DEFAULT_STREAM3R_BOOTSTRAP,
                            label="Bootstrap Stream3R Weights",
                        )
                        stage1_baseline = gr.Number(value=0.08, label="Synthetic Baseline")
                    with gr.Row():
                        stage1_ckpt = gr.Textbox(value=DEFAULT_STAGE1_CKPT, label="MVSplat Checkpoint")
                        stage1_cfg = gr.Textbox(value=DEFAULT_STAGE1_CFG, label="MVSplat Encoder Config")
                    with gr.Row():
                        stage1_w = gr.Number(value=256, label="Input Width", precision=0)
                        stage1_h = gr.Number(value=256, label="Input Height", precision=0)
                        stage1_mvs_w = gr.Number(value=256, label="MVSplat Width", precision=0)
                        stage1_mvs_h = gr.Number(value=256, label="MVSplat Height", precision=0)
                    with gr.Row():
                        stage1_pair_mode = gr.Dropdown(
                            choices=["anchor_first", "adjacent", "all"],
                            value="anchor_first",
                            label="Pair Mode",
                        )
                        stage1_anchor_idx = gr.Number(value=0, label="Anchor Index", precision=0)
                        stage1_max_pairs = gr.Number(value=6, label="Max Pairs (0=all)", precision=0)
                    with gr.Row():
                        stage1_min_opacity = gr.Number(value=0.2, label="Min Opacity")
                        stage1_max_points = gr.Number(value=120000, label="Max Points", precision=0)
                        stage1_outlier_q = gr.Number(value=0.995, label="Outlier Quantile")

                stage1_preview_btn.click(
                    _preview_uploads,
                    inputs=[stage1_video, stage1_upload, stage1_sample_fps],
                    outputs=[stage1_gallery, stage1_log],
                )
                stage1_run_btn.click(
                    _run_stage1_mvsplat,
                    inputs=[
                        stage1_video,
                        stage1_upload,
                        stage1_sample_fps,
                        stage1_device,
                        stage1_ckpt,
                        stage1_cfg,
                        stage1_w,
                        stage1_h,
                        stage1_mvs_w,
                        stage1_mvs_h,
                        stage1_pair_mode,
                        stage1_anchor_idx,
                        stage1_max_pairs,
                        stage1_camera_source,
                        stage1_bootstrap_weights,
                        stage1_baseline,
                        stage1_min_opacity,
                        stage1_max_points,
                        stage1_outlier_q,
                    ],
                    outputs=[stage1_viewer, stage1_glb_file, stage1_ply_file, stage1_log],
                )

            with gr.Tab("Nav3R Full Two-Stage"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### Inputs", elem_classes=["nav3r-section"])
                        nav_video = gr.Video(label="Input Video (optional)")
                        nav_upload = gr.Files(
                            label="Input Images (optional)",
                            file_count="multiple",
                            file_types=["image"],
                        )
                        nav_gallery = gr.Gallery(
                            label="Preview Frames",
                            columns=6,
                            height=220,
                            show_download_button=True,
                            object_fit="contain",
                        )

                        with gr.Row():
                            nav_preview_btn = gr.Button("Preview Uploads")
                            nav_run_btn = gr.Button("Reconstruct Nav3R", variant="primary")

                        nav_log = gr.Textbox(
                            label="Log",
                            lines=6,
                            elem_classes=["nav3r-log"],
                            value="Ready. Upload inputs and click Preview Uploads.",
                        )

                    with gr.Column(scale=3):
                        gr.Markdown("### Nav3R Reconstruction", elem_classes=["nav3r-section"])
                        nav_viewer = gr.Model3D(label="Nav3R Reconstruction", height=720)
                        with gr.Row():
                            nav_glb_file = gr.File(label="Download GLB")
                            nav_ply_file = gr.File(label="Download Reconstruction PLY")
                        nav_stage1_ply_file = gr.File(label="Download Stage-1 Sparse PLY")
                        gr.ClearButton(
                            [
                                nav_video,
                                nav_upload,
                                nav_gallery,
                                nav_viewer,
                                nav_glb_file,
                                nav_ply_file,
                                nav_stage1_ply_file,
                                nav_log,
                            ],
                            value="Clear Nav3R",
                        )

                with gr.Accordion("Nav3R Settings", open=False):
                    with gr.Row():
                        nav_device = gr.Dropdown(
                            choices=gpu_choices,
                            value=default_device,
                            label="Device",
                        )
                        nav_sample_fps = gr.Number(value=1.0, label="Video Sampling FPS")
                        nav_mode = gr.Dropdown(
                            choices=["causal", "window", "full"],
                            value="causal",
                            label="Attention Mode",
                        )
                        nav_prior = gr.Dropdown(
                            choices=["mvsplat", "none"],
                            value="mvsplat",
                            label="Stage-1 Prior Source",
                        )
                    with gr.Row():
                        nav_weights = gr.Textbox(value=DEFAULT_NAV3R_WEIGHTS, label="Nav3R Weights")
                        nav_in_chans = gr.Number(value=6, label="Model in_chans", precision=0)
                    with gr.Row():
                        nav_w = gr.Number(value=518, label="Input Width", precision=0)
                        nav_h = gr.Number(value=392, label="Input Height", precision=0)
                        nav_conf_perc = gr.Number(value=50.0, label="Confidence Percentile")
                        nav_min_conf = gr.Number(value=1e-5, label="Min Confidence")
                        nav_max_export = gr.Number(value=2000000, label="Max Export Points", precision=0)
                    with gr.Row():
                        nav_show_cam = gr.Checkbox(value=True, label="Show Cameras")

                    gr.Markdown("### Stage-1 (MVSplat) Settings")
                    with gr.Row():
                        nav_mvs_ckpt = gr.Textbox(value=DEFAULT_STAGE1_CKPT, label="MVSplat Checkpoint")
                        nav_mvs_cfg = gr.Textbox(value=DEFAULT_STAGE1_CFG, label="MVSplat Encoder Config")
                    with gr.Row():
                        nav_mvs_w = gr.Number(value=256, label="MVSplat Width", precision=0)
                        nav_mvs_h = gr.Number(value=256, label="MVSplat Height", precision=0)
                        nav_pair_mode = gr.Dropdown(
                            choices=["anchor_first", "adjacent", "all"],
                            value="anchor_first",
                            label="Stage-1 Pair Mode",
                        )
                    with gr.Row():
                        nav_anchor_idx = gr.Number(value=0, label="Stage-1 Anchor Index", precision=0)
                        nav_max_pairs = gr.Number(value=4, label="Stage-1 Max Pairs (0=all)", precision=0)
                        nav_min_opacity = gr.Number(value=0.2, label="Min Opacity")
                        nav_max_points = gr.Number(value=120000, label="Stage-1 Max Points", precision=0)
                        nav_outlier_q = gr.Number(value=0.99, label="Outlier Quantile")

                nav_preview_btn.click(
                    _preview_uploads,
                    inputs=[nav_video, nav_upload, nav_sample_fps],
                    outputs=[nav_gallery, nav_log],
                )
                nav_run_btn.click(
                    _run_nav3r_full,
                    inputs=[
                        nav_video,
                        nav_upload,
                        nav_sample_fps,
                        nav_device,
                        nav_weights,
                        nav_in_chans,
                        nav_mode,
                        nav_prior,
                        nav_w,
                        nav_h,
                        nav_conf_perc,
                        nav_min_conf,
                        nav_max_export,
                        nav_show_cam,
                        nav_pair_mode,
                        nav_anchor_idx,
                        nav_max_pairs,
                        nav_mvs_ckpt,
                        nav_mvs_cfg,
                        nav_mvs_w,
                        nav_mvs_h,
                        nav_min_opacity,
                        nav_max_points,
                        nav_outlier_q,
                    ],
                    outputs=[nav_viewer, nav_glb_file, nav_ply_file, nav_stage1_ply_file, nav_log],
                )

    return demo

def main() -> None:
    parser = argparse.ArgumentParser(description="Nav3R expert visualization app")
    parser.add_argument("--server-name", default=os.getenv("NAV3R_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--server-port", type=int, default=int(os.getenv("NAV3R_SERVER_PORT", "7870")))
    parser.add_argument("--share", action="store_true", default=False)
    args = parser.parse_args()

    demo = _build_app()
    demo.queue(max_size=20).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        show_error=True,
        share=args.share,
    )


if __name__ == "__main__":
    main()
