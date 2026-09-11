from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from nav3r.bridge.hints import build_depth_hints_from_sparse_points_batch
from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge
from stream3r.models.components.utils.geometry import unproject_depth_map_to_point_map
from stream3r.models.components.utils.pose_enc import pose_encoding_to_extri_intri
from stream3r.models.stream3r import STream3R
from nav3r.stream_session import StreamSession

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_STREAM3R_CACHE: Dict[str, STream3R] = {}
_MVSPLAT_BRIDGE_CACHE: Dict[str, MVSplatPriorBridge] = {}


def make_run_dir(base_dir: str, prefix: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(base_dir) / f"{prefix}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _natural_sort_key(path_or_name: str) -> List[object]:
    name = Path(path_or_name).name.lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def resolve_uploaded_image_paths(uploaded_files: Sequence[object]) -> List[str]:
    if uploaded_files is None:
        return []
    if isinstance(uploaded_files, (str, Path, dict)):
        uploaded_files = [uploaded_files]

    paths: List[str] = []
    for item in uploaded_files:
        if item is None:
            continue
        if isinstance(item, dict):
            path = item.get("name")
            if path is not None:
                paths.append(str(path))
            continue
        paths.append(str(item))

    image_paths: List[str] = []
    for p in paths:
        suffix = Path(p).suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            image_paths.append(p)
    image_paths.sort(key=_natural_sort_key)
    return image_paths


def load_images_as_tensor(
    image_paths: Sequence[str],
    resolution_wh: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    target_w, target_h = int(resolution_wh[0]), int(resolution_wh[1])
    images: List[torch.Tensor] = []
    for path in image_paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        images.append(tensor)

    if len(images) == 0:
        raise ValueError("No valid images were provided.")
    return torch.stack(images, dim=0).to(device=device)


def build_pairs(
    seq_len: int,
    pair_mode: str,
    anchor_index: int = 0,
    max_pairs: int = 0,
) -> List[Tuple[int, int]]:
    if seq_len < 2:
        raise ValueError("Need at least 2 images.")

    pairs: List[Tuple[int, int]] = []
    if pair_mode == "adjacent":
        pairs = [(i, i + 1) for i in range(seq_len - 1)]
    elif pair_mode == "all":
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                pairs.append((i, j))
    elif pair_mode == "anchor_first":
        anchor = anchor_index if anchor_index >= 0 else seq_len + anchor_index
        anchor = max(0, min(anchor, seq_len - 1))
        pairs = [(anchor, i) for i in range(seq_len) if i != anchor]
    else:
        raise ValueError(f"Unsupported pair_mode: {pair_mode}")

    if max_pairs > 0:
        pairs = pairs[:max_pairs]
    if len(pairs) == 0:
        raise ValueError("No valid frame pairs were generated.")
    return pairs


def build_synthetic_cameras(
    seq_len: int,
    image_hw: Tuple[int, int],
    device: torch.device,
    baseline: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor]:
    h, w = int(image_hw[0]), int(image_hw[1])
    fx = 0.9 * float(w)
    fy = 0.9 * float(h)
    cx = 0.5 * float(w)
    cy = 0.5 * float(h)

    intrinsics = torch.zeros((seq_len, 3, 3), device=device, dtype=torch.float32)
    intrinsics[:, 0, 0] = fx
    intrinsics[:, 1, 1] = fy
    intrinsics[:, 0, 2] = cx
    intrinsics[:, 1, 2] = cy
    intrinsics[:, 2, 2] = 1.0

    pose_c2w = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(seq_len, 1, 1)
    center = (seq_len - 1) / 2.0
    for i in range(seq_len):
        pose_c2w[i, 0, 3] = (float(i) - center) * baseline
    return pose_c2w, intrinsics


def _select_best_prefix(
    state_dict: Dict[str, torch.Tensor],
    model_state: Dict[str, torch.Tensor],
) -> str:
    prefixes = ("", "net.", "module.", "module.net.", "model.", "model.net.")
    model_keys = set(model_state.keys())
    best_prefix = ""
    best_overlap = -1
    for prefix in prefixes:
        if prefix == "":
            candidate = state_dict
        else:
            candidate = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        overlap = sum(1 for k in candidate.keys() if k in model_keys)
        if overlap > best_overlap:
            best_overlap = overlap
            best_prefix = prefix
    return best_prefix


def _load_state_dict(weights_path: str) -> Dict[str, torch.Tensor]:
    if weights_path.endswith(".safetensors"):
        state_dict = load_file(weights_path)
    elif weights_path.endswith(".pt") or weights_path.endswith(".ckpt"):
        state_dict = torch.load(weights_path, map_location="cpu")
    else:
        raise ValueError(f"Unsupported weights format: {weights_path}")

    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    return state_dict


def get_stream3r_model(
    weights_path: str,
    in_chans: int,
    device: torch.device,
    strict: bool = False,
    hint_adapter_init_scale: float = 0.0,
    local_hint_fusion: bool = False,
    local_hint_hidden_dim: int = 64,
    pose_uncertainty_fusion: bool = False,
    pose_uncertainty_mass_preserving: bool = False,
) -> Tuple[STream3R, torch.nn.modules.module._IncompatibleKeys, str]:
    cache_key = "|".join(
        [
            str(Path(weights_path).resolve()),
            str(in_chans),
            f"{device.type}:{device.index}",
            f"hint_scale={hint_adapter_init_scale}",
            f"local={int(local_hint_fusion)}",
            f"local_dim={local_hint_hidden_dim}",
            f"pose_unc={int(pose_uncertainty_fusion)}",
            f"pose_unc_mass={int(pose_uncertainty_mass_preserving)}",
        ]
    )
    if cache_key in _STREAM3R_CACHE:
        model = _STREAM3R_CACHE[cache_key]
        return model, torch.nn.modules.module._IncompatibleKeys([], []), "cached"

    model = STream3R(
        in_chans=in_chans,
        hint_adapter_init_scale=hint_adapter_init_scale,
        local_hint_fusion=local_hint_fusion,
        local_hint_hidden_dim=local_hint_hidden_dim,
        pose_uncertainty_fusion=pose_uncertainty_fusion,
        pose_uncertainty_mass_preserving=pose_uncertainty_mass_preserving,
    ).to(device)
    state_dict = _load_state_dict(weights_path)
    prefix = _select_best_prefix(state_dict, model.state_dict())
    if prefix:
        state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    msg = model.load_state_dict(state_dict, strict=strict)
    model.eval()
    _STREAM3R_CACHE[cache_key] = model
    return model, msg, prefix


def get_mvsplat_bridge(
    checkpoint_path: str,
    encoder_cfg_path: str,
    device: torch.device,
) -> MVSplatPriorBridge:
    cache_key = f"{Path(checkpoint_path).resolve()}|{Path(encoder_cfg_path).resolve()}|{device.type}:{device.index}"
    if cache_key in _MVSPLAT_BRIDGE_CACHE:
        return _MVSPLAT_BRIDGE_CACHE[cache_key]
    bridge = MVSplatPriorBridge(
        checkpoint_path=checkpoint_path,
        encoder_cfg_path=encoder_cfg_path,
        device=device,
    )
    _MVSPLAT_BRIDGE_CACHE[cache_key] = bridge
    return bridge


@torch.no_grad()
def estimate_cameras_with_stream3r(
    images_schw: torch.Tensor,
    bootstrap_weights: str,
    device: torch.device,
    mode: str = "causal",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model, _, _ = get_stream3r_model(
        weights_path=bootstrap_weights,
        in_chans=3,
        device=device,
        strict=False,
    )

    if mode in ("causal", "window"):
        session = StreamSession(model, mode=mode)
        preds = None
        for i in range(images_schw.shape[0]):
            preds = session.forward_stream(images_schw[i : i + 1])
        session.clear()
    else:
        preds = model(images_schw.unsqueeze(0), mode=mode)

    if preds is None:
        raise RuntimeError("Failed to estimate cameras: empty predictions from Stream3R")

    extrinsic_w2c_3x4, intrinsics = pose_encoding_to_extri_intri(
        preds["pose_enc"],
        image_size_hw=images_schw.shape[-2:],
    )
    seq_len = extrinsic_w2c_3x4.shape[1]
    extrinsic_w2c_4x4 = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(seq_len, 1, 1)
    extrinsic_w2c_4x4[:, :3, :4] = extrinsic_w2c_3x4[0].float()
    pose_c2w = torch.linalg.inv(extrinsic_w2c_4x4)
    return pose_c2w, intrinsics[0].float(), extrinsic_w2c_4x4


def merge_sparse_points(
    points_list: Sequence[torch.Tensor],
    weights_list: Optional[Sequence[torch.Tensor]] = None,
    min_weight: Optional[float] = 0.2,
    outlier_quantile: float = 0.995,
    max_points: int = 120000,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    non_empty_points = [p for p in points_list if p is not None and p.numel() > 0]
    if len(non_empty_points) == 0:
        return torch.empty((0, 3), dtype=torch.float32), None

    points = torch.cat(non_empty_points, dim=0).float()
    weights: Optional[torch.Tensor] = None

    if weights_list is not None:
        non_empty_weights = [w for w in weights_list if w is not None and w.numel() > 0]
        if len(non_empty_weights) > 0:
            weights = torch.cat(non_empty_weights, dim=0).float()
            n = min(points.shape[0], weights.shape[0])
            points = points[:n]
            weights = weights[:n]

    finite = torch.isfinite(points).all(dim=-1)
    points = points[finite]
    if weights is not None:
        weights = weights[finite]
        finite_w = torch.isfinite(weights)
        points = points[finite_w]
        weights = weights[finite_w]
        if min_weight is not None:
            keep = weights > float(min_weight)
            points = points[keep]
            weights = weights[keep]

    if points.shape[0] >= 64 and outlier_quantile < 1.0:
        center = points.median(dim=0).values
        dist = torch.norm(points - center, dim=-1)
        radius = torch.quantile(dist, float(outlier_quantile))
        keep = dist <= radius
        if keep.any():
            points = points[keep]
            if weights is not None:
                weights = weights[keep]

    if max_points > 0 and points.shape[0] > max_points:
        if weights is not None and weights.shape[0] == points.shape[0]:
            keep_idx = torch.topk(weights, k=max_points, largest=True, sorted=False).indices
        else:
            keep_idx = torch.linspace(0, points.shape[0] - 1, steps=max_points).long()
        points = points[keep_idx]
        if weights is not None:
            weights = weights[keep_idx]
    return points, weights


def weights_to_colors01(weights: Optional[torch.Tensor], n: int) -> Optional[np.ndarray]:
    if n <= 0:
        return None
    if weights is None or weights.numel() != n:
        return np.full((n, 3), 0.8, dtype=np.float32)

    w = weights.detach().cpu().float().numpy()
    w_min = float(w.min())
    w_max = float(w.max())
    denom = max(w_max - w_min, 1e-6)
    wn = (w - w_min) / denom
    r = wn
    g = 0.2 + 0.6 * (1.0 - np.abs(2.0 * wn - 1.0))
    b = 1.0 - wn
    return np.stack([r, g, b], axis=1).astype(np.float32)


def save_point_cloud_ply(
    points: np.ndarray,
    colors_01: Optional[np.ndarray],
    out_path: str,
) -> str:
    try:
        import open3d as o3d
    except Exception as exc:
        raise RuntimeError(f"open3d is required for ply export: {exc}") from exc

    pts = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.shape[0] == 0:
        raise ValueError("Empty point cloud after filtering.")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    if colors_01 is not None:
        cols = np.asarray(colors_01, dtype=np.float32)
        if cols.shape[0] == finite.shape[0]:
            cols = cols[finite]
        if cols.shape[0] == pts.shape[0]:
            pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(out), pcd)
    return str(out.resolve())


def save_point_cloud_glb(
    points: np.ndarray,
    colors_01: Optional[np.ndarray],
    out_path: str,
) -> str:
    try:
        import trimesh
    except Exception as exc:
        raise RuntimeError(f"trimesh is required for glb export: {exc}") from exc

    pts = np.asarray(points, dtype=np.float32)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.shape[0] == 0:
        raise ValueError("Empty point cloud after filtering.")

    if colors_01 is None:
        cols = np.full((pts.shape[0], 3), 0.8, dtype=np.float32)
    else:
        cols = np.asarray(colors_01, dtype=np.float32)
        if cols.shape[0] == finite.shape[0]:
            cols = cols[finite]
        if cols.shape[0] != pts.shape[0]:
            cols = np.full((pts.shape[0], 3), 0.8, dtype=np.float32)
        cols = np.clip(cols, 0.0, 1.0)

    pc = trimesh.PointCloud(vertices=pts, colors=(cols * 255.0).astype(np.uint8))
    scene = trimesh.Scene()
    scene.add_geometry(pc)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(file_obj=str(out))
    return str(out.resolve())


def compose_depth_hint_channels(
    depth_hints: torch.Tensor,
    depth_masks: torch.Tensor,
    depth_confidence: torch.Tensor,
    in_chans: int,
    hint_confidence_mode: str = "mask_confidence",
) -> Optional[torch.Tensor]:
    """Compose Nav3R hint channels exactly as the training/evaluation pipeline does."""
    extra_channels = max(int(in_chans) - 3, 0)
    if extra_channels <= 0:
        return None
    if hint_confidence_mode not in {"binary", "continuous", "mask_confidence"}:
        raise ValueError(
            "hint_confidence_mode must be 'binary', 'continuous', or "
            f"'mask_confidence', got {hint_confidence_mode}"
        )

    depth_hints = depth_hints.float()
    depth_masks = depth_masks.float()
    depth_confidence = depth_confidence.float()
    if extra_channels == 1:
        return depth_hints[:, :, :1]

    if hint_confidence_mode == "binary":
        hint_aux = depth_masks
    elif hint_confidence_mode == "continuous":
        hint_aux = depth_confidence
    else:
        hint_aux = torch.cat([depth_masks, depth_confidence], dim=2)

    hint_channels = torch.cat([depth_hints, hint_aux], dim=2)
    if hint_channels.shape[2] < extra_channels:
        pad_channels = extra_channels - hint_channels.shape[2]
        pad = torch.zeros(
            hint_channels.shape[0],
            hint_channels.shape[1],
            pad_channels,
            hint_channels.shape[3],
            hint_channels.shape[4],
            device=hint_channels.device,
            dtype=hint_channels.dtype,
        )
        hint_channels = torch.cat([hint_channels, pad], dim=2)
    return hint_channels[:, :, :extra_channels]


def sparse_points_to_hints(
    sparse_points: torch.Tensor,
    point_weights: Optional[torch.Tensor],
    poses_c2w: torch.Tensor,  # [S, 4, 4]
    intrinsics: torch.Tensor,  # [S, 3, 3]
    image_hw: Tuple[int, int],
    in_chans: int,
    min_weight: float = 0.2,
    hint_confidence_mode: str = "mask_confidence",
) -> Tuple[Optional[torch.Tensor], float]:
    extra = max(in_chans - 3, 0)
    if extra <= 0 or sparse_points.numel() == 0:
        return None, 0.0

    pw_batch = [point_weights] if point_weights is not None else None
    hints, masks, confidence = build_depth_hints_from_sparse_points_batch(
        sparse_points_per_batch=[sparse_points],
        poses_c2w=poses_c2w.unsqueeze(0),
        intrinsics=intrinsics.unsqueeze(0),
        image_hw=image_hw,
        point_weights_per_batch=pw_batch,
        min_weight=min_weight,
        return_confidence=True,
    )
    coverage = float(masks.float().mean().item())
    hint_channels = compose_depth_hint_channels(
        depth_hints=hints,
        depth_masks=masks,
        depth_confidence=confidence,
        in_chans=in_chans,
        hint_confidence_mode=hint_confidence_mode,
    )
    return hint_channels, coverage


def predictions_to_export_dict(
    predictions: Dict[str, torch.Tensor],
    image_hw: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    pose_enc = predictions["pose_enc"]
    extrinsic_w2c, intrinsic = pose_encoding_to_extri_intri(
        pose_enc,
        image_size_hw=image_hw,
    )

    out: Dict[str, np.ndarray] = {
        "world_points": predictions["world_points"][0].detach().cpu().numpy(),
        "world_points_conf": predictions["world_points_conf"][0].detach().cpu().numpy(),
        "images": predictions["images"][0].detach().cpu().numpy(),
        "extrinsic": extrinsic_w2c[0].detach().cpu().numpy(),
        "intrinsic": intrinsic[0].detach().cpu().numpy(),
    }
    if "depth" in predictions and predictions["depth"] is not None:
        depth = predictions["depth"][0].detach().cpu().numpy()
        world_from_depth = unproject_depth_map_to_point_map(
            depth_map=depth,
            extrinsics_cam=out["extrinsic"],
            intrinsics_cam=out["intrinsic"],
        )
        out["world_points_from_depth"] = world_from_depth
    return out


def extract_colored_points_from_predictions(
    predictions: Dict[str, np.ndarray],
    conf_percentile: float = 50.0,
    min_conf: float = 1e-5,
    max_points: int = 2_000_000,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    points = predictions["world_points"].reshape(-1, 3)
    conf = predictions["world_points_conf"].reshape(-1)
    images = predictions["images"]
    if images.ndim == 4 and images.shape[1] == 3:
        colors = np.transpose(images, (0, 2, 3, 1)).reshape(-1, 3)
    else:
        colors = images.reshape(-1, 3)

    valid = np.isfinite(points).all(axis=1) & np.isfinite(conf) & (conf > float(min_conf))
    if valid.any():
        conf_valid = conf[valid]
        if conf_percentile > 0:
            thr = float(np.percentile(conf_valid, float(conf_percentile)))
            valid = valid & (conf >= thr)
        else:
            thr = float(conf_valid.min())
    else:
        thr = float("nan")

    points_kept = points[valid]
    colors_kept = colors[valid]
    conf_kept = conf[valid]

    if max_points > 0 and points_kept.shape[0] > max_points:
        keep_idx = np.argpartition(conf_kept, -max_points)[-max_points:]
        points_kept = points_kept[keep_idx]
        colors_kept = colors_kept[keep_idx]

    stats = {
        "points_total": float(points.shape[0]),
        "points_kept": float(points_kept.shape[0]),
        "conf_threshold_percentile": float(conf_percentile),
        "conf_threshold_value": float(thr) if np.isfinite(thr) else -1.0,
    }
    return points_kept.astype(np.float32), np.clip(colors_kept.astype(np.float32), 0.0, 1.0), stats
