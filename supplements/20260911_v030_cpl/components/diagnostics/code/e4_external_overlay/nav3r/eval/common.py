from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from nav3r.bridge.hints import build_depth_hints_from_sparse_points_batch
from nav3r.bridge.pose_noise import perturb_camera_poses
from nav3r.bridge.empirical_pose import perturb_camera_poses_empirical
from nav3r.eval.confidence_intervention import intervene_confidence_channel

if TYPE_CHECKING:
    from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge


def resolve_geometry_camera_mode(
    *,
    diagnostic_input_pose_geometry: bool,
    diagnostic_camera_component: Optional[str],
    geometry_camera_policy: str,
) -> str:
    if diagnostic_input_pose_geometry and diagnostic_camera_component is not None:
        raise ValueError(
            "Use either --diagnostic_input_pose_geometry or "
            "--diagnostic_camera_component, not both"
        )
    if (
        geometry_camera_policy != "predicted"
        and (diagnostic_input_pose_geometry or diagnostic_camera_component is not None)
    ):
        raise ValueError(
            "Production --geometry_camera_policy cannot be combined with a diagnostic camera flag"
        )
    return (
        diagnostic_camera_component
        or ("supplied_both" if diagnostic_input_pose_geometry else None)
        or geometry_camera_policy
    )


def select_reconstruction_cameras(
    predicted_w2c: torch.Tensor,
    predicted_intrinsics: torch.Tensor,
    supplied_c2w: torch.Tensor,
    supplied_intrinsics: torch.Tensor,
    *,
    use_supplied_pose: bool,
    use_supplied_intrinsics: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select camera matrices used only for final depth unprojection.

    The default path preserves Stream3R's predicted camera. The supplied-pose
    path is an explicit diagnostic for pipelines where the same external pose
    already feeds MVSplat; it must never become implicit evaluator behaviour.

    ``Regr3D_t`` expects predicted points in the first camera's coordinate
    system and independently transforms ground truth into that same gauge.
    Supplied dataset poses are absolute camera-to-world matrices, so they must
    first be expressed relative to frame zero. Returning absolute supplied
    poses here would silently compare two different coordinate systems in the
    legacy Raw metrics even though the metric-anchored metrics look sensible.
    """
    if predicted_w2c.shape[-2:] != (3, 4):
        raise ValueError("predicted_w2c must end in [3,4]")
    if supplied_c2w.shape[-2:] != (4, 4):
        raise ValueError("supplied_c2w must end in [4,4]")
    if predicted_w2c.shape[:2] != supplied_c2w.shape[:2]:
        raise ValueError("predicted and supplied cameras must share [B,S]")
    if predicted_intrinsics.shape != supplied_intrinsics.shape:
        raise ValueError("predicted and supplied intrinsics must share shape")
    if predicted_intrinsics.shape[:2] != predicted_w2c.shape[:2]:
        raise ValueError("intrinsics must share the camera [B,S] dimensions")

    # Backwards compatibility: the original diagnostic flag selected the full
    # supplied camera (extrinsics and intrinsics). Component ablations can now
    # override the intrinsic source without changing that established path.
    if use_supplied_intrinsics is None:
        use_supplied_intrinsics = use_supplied_pose
    selected_intrinsics = (
        supplied_intrinsics if use_supplied_intrinsics else predicted_intrinsics
    )

    if use_supplied_pose:
        anchor_w2c = torch.linalg.inv(supplied_c2w[:, :1])
        relative_c2w = anchor_w2c @ supplied_c2w
        relative_w2c = torch.linalg.inv(relative_c2w)
        return relative_w2c[..., :3, :], selected_intrinsics, relative_c2w

    predicted_w2c_h = torch.eye(
        4,
        device=predicted_w2c.device,
        dtype=predicted_w2c.dtype,
    ).expand(*predicted_w2c.shape[:2], 4, 4).clone()
    predicted_w2c_h[..., :3, :] = predicted_w2c
    return predicted_w2c, selected_intrinsics, torch.linalg.inv(predicted_w2c_h)


def select_best_prefix(
    state_dict: Dict[str, torch.Tensor],
    model_state_dict: Dict[str, torch.Tensor],
) -> str:
    prefixes = ("", "net.", "module.", "module.net.", "model.", "model.net.")
    model_keys = set(model_state_dict.keys())

    best_prefix = ""
    best_overlap = -1
    for prefix in prefixes:
        if prefix == "":
            candidate = state_dict
        else:
            candidate = {
                k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)
            }
        overlap = sum(1 for k in candidate if k in model_keys)
        if overlap > best_overlap:
            best_overlap = overlap
            best_prefix = prefix
    return best_prefix


def normalize_state_dict(
    state_dict: Dict[str, torch.Tensor],
    model_state_dict: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], str]:
    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]

    prefix = select_best_prefix(state_dict, model_state_dict)
    if prefix:
        state_dict = {
            k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)
        }
    return state_dict, prefix


def load_stream3r_weights(
    model: torch.nn.Module,
    weights_path: str,
    strict: bool = True,
) -> Tuple[str, torch.nn.modules.module._IncompatibleKeys]:
    if weights_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(weights_path)
    elif weights_path.endswith(".pt") or weights_path.endswith(".ckpt"):
        state_dict = torch.load(weights_path, map_location="cpu")
    else:
        raise ValueError(f"Unsupported weights format: {weights_path}")

    normalized_state_dict, used_prefix = normalize_state_dict(
        state_dict, model.state_dict()
    )
    load_msg = model.load_state_dict(normalized_state_dict, strict=strict)
    return used_prefix, load_msg


def resolve_anchor_index(idx: int, seq_len: int) -> int:
    return idx if idx >= 0 else seq_len + idx


def default_anchor_pair(anchor_indices: Sequence[int], seq_len: int) -> Tuple[int, int]:
    if seq_len < 2:
        return 0, 0
    anchor0 = resolve_anchor_index(anchor_indices[0], seq_len)
    anchor1 = resolve_anchor_index(anchor_indices[1], seq_len)
    anchor0 = int(max(0, min(anchor0, seq_len - 1)))
    anchor1 = int(max(0, min(anchor1, seq_len - 1)))
    if anchor0 == anchor1:
        anchor1 = seq_len - 1 if anchor0 != seq_len - 1 else 0
    return (anchor0, anchor1) if anchor0 < anchor1 else (anchor1, anchor0)


def sample_points_for_overlap(points: torch.Tensor, max_points: int) -> torch.Tensor:
    if points.shape[0] <= max_points:
        return points
    keep_idx = torch.linspace(
        0, points.shape[0] - 1, steps=max_points, device=points.device
    ).long()
    return points[keep_idx]


def project_valid_ratio_to_view(
    points_world: torch.Tensor,
    pose_c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    image_hw: Tuple[int, int],
) -> float:
    if points_world.numel() == 0:
        return 0.0
    h, w = image_hw
    points = points_world.to(dtype=torch.float32)
    finite_points = torch.isfinite(points).all(dim=-1)
    points = points[finite_points]
    if points.numel() == 0:
        return 0.0

    ones = torch.ones((points.shape[0], 1), device=points.device, dtype=points.dtype)
    points_h = torch.cat([points, ones], dim=-1)
    pose_w2c = torch.linalg.inv(pose_c2w.to(dtype=torch.float32))
    points_cam = (pose_w2c @ points_h.t()).t()[:, :3]
    z = points_cam[:, 2]
    valid = torch.isfinite(z) & (z > 1e-6)
    if not valid.any():
        return 0.0

    k = intrinsics.to(dtype=torch.float32)
    xy_h = (k @ points_cam.t()).t()
    u = xy_h[:, 0] / (xy_h[:, 2] + 1e-6)
    v = xy_h[:, 1] / (xy_h[:, 2] + 1e-6)
    valid = valid & torch.isfinite(u) & torch.isfinite(v)
    valid = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return float(valid.float().mean().item())


def estimate_pair_overlap_ratio(
    views: List[Dict[str, object]],
    batch_idx: int,
    pair: Tuple[int, int],
    image_hw: Tuple[int, int],
    overlap_points: int,
) -> float:
    i, j = pair
    if "pts3d" not in views[i] or "pts3d" not in views[j]:
        return 0.0
    if "valid_mask" not in views[i] or "valid_mask" not in views[j]:
        return 0.0

    pts_i = views[i]["pts3d"][batch_idx]  # type: ignore[index]
    msk_i = views[i]["valid_mask"][batch_idx].bool()  # type: ignore[index]
    pts_i = pts_i[msk_i] if msk_i.any() else pts_i.new_empty((0, 3))
    pts_i = sample_points_for_overlap(pts_i, overlap_points)

    pts_j = views[j]["pts3d"][batch_idx]  # type: ignore[index]
    msk_j = views[j]["valid_mask"][batch_idx].bool()  # type: ignore[index]
    pts_j = pts_j[msk_j] if msk_j.any() else pts_j.new_empty((0, 3))
    pts_j = sample_points_for_overlap(pts_j, overlap_points)
    if pts_i.shape[0] == 0 or pts_j.shape[0] == 0:
        return 0.0

    overlap_i_to_j = project_valid_ratio_to_view(
        points_world=pts_i,
        pose_c2w=views[j]["camera_pose"][batch_idx],  # type: ignore[index]
        intrinsics=views[j]["camera_intrinsics"][batch_idx],  # type: ignore[index]
        image_hw=image_hw,
    )
    overlap_j_to_i = project_valid_ratio_to_view(
        points_world=pts_j,
        pose_c2w=views[i]["camera_pose"][batch_idx],  # type: ignore[index]
        intrinsics=views[i]["camera_intrinsics"][batch_idx],  # type: ignore[index]
        image_hw=image_hw,
    )
    return float(min(overlap_i_to_j, overlap_j_to_i))


def select_anchor_pair(
    views: List[Dict[str, object]],
    batch_idx: int,
    anchor_indices: Sequence[int],
    anchor_overlap_min: float,
    anchor_overlap_points: int,
    anchor_eval_candidates: int,
) -> Tuple[int, int]:
    seq_len = len(views)
    if seq_len < 2:
        return (0, 0)

    centers = []
    for s_idx in range(seq_len):
        pose = views[s_idx]["camera_pose"][batch_idx]  # type: ignore[index]
        center = pose[:3, 3].float()
        if not torch.isfinite(center).all():
            return default_anchor_pair(anchor_indices, seq_len)
        centers.append(center)
    centers_tensor = torch.stack(centers, dim=0)
    dists = torch.cdist(centers_tensor, centers_tensor, p=2)

    candidates: List[Tuple[float, int, int]] = []
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            candidates.append((float(dists[i, j].item()), i, j))
    if len(candidates) == 0:
        return default_anchor_pair(anchor_indices, seq_len)

    image_hw = tuple(views[0]["img"].shape[-2:])  # type: ignore[index]
    candidates.sort(key=lambda x: x[0], reverse=True)
    overlap_candidates = candidates[: max(1, int(anchor_eval_candidates))]
    scored: List[Tuple[float, float, float, int, int]] = []
    for baseline, i, j in overlap_candidates:
        overlap = estimate_pair_overlap_ratio(
            views=views,
            batch_idx=batch_idx,
            pair=(i, j),
            image_hw=image_hw,  # type: ignore[arg-type]
            overlap_points=anchor_overlap_points,
        )
        if overlap < anchor_overlap_min:
            continue
        scored.append((baseline * overlap, overlap, baseline, i, j))
    if len(scored) == 0:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return (candidates[0][1], candidates[0][2])

    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    _, _, _, best_i, best_j = scored[0]
    return (best_i, best_j)


def merge_and_filter_sparse_points(
    points_list: List[torch.Tensor],
    weights_list: Optional[List[torch.Tensor]],
    min_point_weight: float,
    max_points: int,
    point_outlier_quantile: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    non_empty_points = [p for p in points_list if p is not None and p.numel() > 0]
    if len(non_empty_points) == 0:
        if len(points_list) > 0 and points_list[0] is not None:
            point_dtype = points_list[0].dtype
            point_device = points_list[0].device
        else:
            point_dtype = torch.float32
            point_device = torch.device("cpu")
        empty_points = torch.empty((0, 3), device=point_device, dtype=point_dtype)
        if weights_list is None:
            return empty_points, None
        empty_weights = torch.empty((0,), device=point_device, dtype=point_dtype)
        return empty_points, empty_weights

    points = torch.cat(non_empty_points, dim=0)
    weights: Optional[torch.Tensor] = None
    if weights_list is not None:
        non_empty_weights = [w for w in weights_list if w is not None and w.numel() > 0]
        if len(non_empty_weights) > 0:
            weights = torch.cat(non_empty_weights, dim=0)
    if weights is not None and weights.shape[0] != points.shape[0]:
        n = min(weights.shape[0], points.shape[0])
        points = points[:n]
        weights = weights[:n]

    finite_mask = torch.isfinite(points).all(dim=-1)
    points = points[finite_mask]
    if weights is not None:
        weights = weights[finite_mask]
        finite_w = torch.isfinite(weights)
        points = points[finite_w]
        weights = weights[finite_w]
        keep_w = weights > float(min_point_weight)
        points = points[keep_w]
        weights = weights[keep_w]

    if points.shape[0] >= 64 and point_outlier_quantile < 1.0:
        points_stats = points
        if points_stats.dtype not in (torch.float32, torch.float64):
            points_stats = points_stats.float()
        center = points_stats.median(dim=0).values
        dist = torch.norm(points_stats - center, dim=-1)
        radius = torch.quantile(dist, float(point_outlier_quantile))
        keep = dist <= radius
        if keep.any():
            points = points[keep]
            if weights is not None:
                weights = weights[keep]

    if max_points > 0 and points.shape[0] > max_points:
        if weights is not None and weights.shape[0] == points.shape[0]:
            keep_idx = torch.topk(
                weights, k=max_points, largest=True, sorted=False
            ).indices
        else:
            keep_idx = torch.linspace(
                0, points.shape[0] - 1, steps=max_points, device=points.device
            ).long()
        points = points[keep_idx]
        if weights is not None:
            weights = weights[keep_idx]

    return points, weights


def collect_gt_sparse_points(
    views: List[Dict[str, object]],
    anchor_indices: Sequence[int],
    max_points: int,
    anchor_overlap_min: float = 0.18,
    anchor_overlap_points: int = 4096,
    anchor_eval_candidates: int = 16,
    point_outlier_quantile: float = 0.995,
) -> List[torch.Tensor]:
    batch_size = views[0]["img"].shape[0]  # type: ignore[index]

    sparse_points_per_batch: List[torch.Tensor] = []
    for b_idx in range(batch_size):
        anchor_pair = select_anchor_pair(
            views=views,
            batch_idx=b_idx,
            anchor_indices=anchor_indices,
            anchor_overlap_min=anchor_overlap_min,
            anchor_overlap_points=anchor_overlap_points,
            anchor_eval_candidates=anchor_eval_candidates,
        )
        anchors = sorted(set(anchor_pair))
        points_b: List[torch.Tensor] = []
        for a_idx in anchors:
            pts3d = views[a_idx]["pts3d"][b_idx]  # type: ignore[index]
            valid = views[a_idx]["valid_mask"][b_idx].bool()  # type: ignore[index]
            if valid.any():
                points_b.append(pts3d[valid])
        if len(points_b) == 0:
            points = torch.empty(
                (0, 3),
                device=views[0]["img"].device,  # type: ignore[index]
                dtype=views[0]["img"].dtype,  # type: ignore[index]
            )
        else:
            points, _ = merge_and_filter_sparse_points(
                points_list=points_b,
                weights_list=None,
                min_point_weight=0.0,
                max_points=max_points,
                point_outlier_quantile=point_outlier_quantile,
            )
        sparse_points_per_batch.append(points)

    return sparse_points_per_batch


@torch.no_grad()
def collect_mvsplat_sparse_points(
    views: List[Dict[str, object]],
    anchor_indices: Sequence[int],
    bridge: "MVSplatPriorBridge",
    mvsplat_resolution_hw: Tuple[int, int],
    mvsplat_near: float,
    mvsplat_far: float,
    mvsplat_adaptive_depth: bool,
    mvsplat_reference_baseline: float,
    mvsplat_depth_scale_min: float,
    mvsplat_depth_scale_max: float,
    mvsplat_depth_adaptation_lower_ratio: float,
    mvsplat_depth_adaptation_upper_ratio: float,
    min_point_weight: float,
    max_points: int,
    anchor_overlap_min: float = 0.18,
    anchor_overlap_points: int = 4096,
    anchor_eval_candidates: int = 16,
    point_outlier_quantile: float = 0.995,
    debug_collector: Optional[Dict[str, Any]] = None,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    batch_size = views[0]["img"].shape[0]  # type: ignore[index]

    sparse_points_per_batch: List[torch.Tensor] = []
    point_weights_per_batch: List[torch.Tensor] = []
    adaptive_stats: List[Dict[str, float]] = []

    for b_idx in range(batch_size):
        anchor0, anchor1 = select_anchor_pair(
            views=views,
            batch_idx=b_idx,
            anchor_indices=anchor_indices,
            anchor_overlap_min=anchor_overlap_min,
            anchor_overlap_points=anchor_overlap_points,
            anchor_eval_candidates=anchor_eval_candidates,
        )
        image0 = ((views[anchor0]["img"][b_idx] + 1.0) / 2.0).clamp(0.0, 1.0)  # type: ignore[index]
        image1 = ((views[anchor1]["img"][b_idx] + 1.0) / 2.0).clamp(0.0, 1.0)  # type: ignore[index]
        pose0 = views[anchor0]["camera_pose"][b_idx]  # type: ignore[index]
        pose1 = views[anchor1]["camera_pose"][b_idx]  # type: ignore[index]
        k0 = views[anchor0]["camera_intrinsics"][b_idx]  # type: ignore[index]
        k1 = views[anchor1]["camera_intrinsics"][b_idx]  # type: ignore[index]

        prior = bridge.infer_sparse_prior(
            image0=image0,
            image1=image1,
            pose0_c2w=pose0,
            pose1_c2w=pose1,
            k0_pixel=k0,
            k1_pixel=k1,
            mvs_image_hw=mvsplat_resolution_hw,
            near=mvsplat_near,
            far=mvsplat_far,
            adaptive_depth=mvsplat_adaptive_depth,
            reference_baseline=mvsplat_reference_baseline,
            depth_scale_min=mvsplat_depth_scale_min,
            depth_scale_max=mvsplat_depth_scale_max,
            depth_adaptation_lower_ratio=mvsplat_depth_adaptation_lower_ratio,
            depth_adaptation_upper_ratio=mvsplat_depth_adaptation_upper_ratio,
            min_opacity=min_point_weight,
            max_points=max_points,
        )

        merged_points, merged_weights = merge_and_filter_sparse_points(
            points_list=[prior["points_world"]],
            weights_list=[prior["point_weights"]],
            min_point_weight=min_point_weight,
            max_points=max_points,
            point_outlier_quantile=point_outlier_quantile,
        )
        if merged_weights is None:
            merged_weights = torch.ones(
                (merged_points.shape[0],),
                device=merged_points.device,
                dtype=merged_points.dtype,
            )
        sparse_points_per_batch.append(merged_points)
        point_weights_per_batch.append(merged_weights)
        adaptive_stats.append(
            {
                key: float(prior[key].detach().cpu())
                for key in ("anchor_baseline", "depth_scale", "used_near", "used_far")
            }
        )

    if debug_collector is not None:
        debug_collector["mvsplat_adaptive_stats"] = adaptive_stats

    return sparse_points_per_batch, point_weights_per_batch


def prepare_nav3r_input_poses(
    views: List[Dict[str, object]],
    *,
    pose_noise_translation_std: float = 0.0,
    pose_noise_rotation_deg_std: float = 0.0,
    pose_noise_probability: float = 1.0,
    pose_noise_generator: Optional[torch.Generator] = None,
    pose_residual_bank: Optional[torch.Tensor] = None,
    pose_residual_scale: float = 1.0,
    return_pose_uncertainty: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Return the single external-pose realization used by Nav3R.

    Keeping this operation outside hint construction lets evaluation reuse the
    exact same clean/noisy pose tensor for both MVSplat hint generation and
    final point-cloud unprojection. Sampling those paths independently would
    create a physically inconsistent reconstruction and an unpaired robustness
    experiment.
    """
    poses_c2w = torch.stack([view["camera_pose"] for view in views], dim=1)  # type: ignore[index]
    if pose_residual_bank is not None:
        return perturb_camera_poses_empirical(
            poses_c2w,
            pose_residual_bank,
            probability=pose_noise_probability,
            residual_scale=pose_residual_scale,
            keep_first=True,
            generator=pose_noise_generator,
            return_uncertainty=return_pose_uncertainty,
        )
    if pose_noise_translation_std > 0 or pose_noise_rotation_deg_std > 0:
        return perturb_camera_poses(
            poses_c2w,
            translation_std=pose_noise_translation_std,
            rotation_std_deg=pose_noise_rotation_deg_std,
            probability=pose_noise_probability,
            keep_first=True,
            generator=pose_noise_generator,
            return_uncertainty=return_pose_uncertainty,
        )
    if not return_pose_uncertainty:
        return poses_c2w
    uncertainty = torch.zeros(
        poses_c2w.shape[0],
        poses_c2w.shape[1],
        2,
        device=poses_c2w.device,
        dtype=poses_c2w.dtype,
    )
    return poses_c2w, uncertainty


@torch.no_grad()
def build_nav3r_depth_hints(
    views: List[Dict[str, object]],
    prior_source: str,
    in_chans: int,
    anchor_indices: Sequence[int],
    anchor_overlap_min: float,
    anchor_overlap_points: int,
    anchor_eval_candidates: int,
    max_points: int,
    min_point_weight: float,
    point_outlier_quantile: float,
    mvsplat_resolution_hw: Tuple[int, int],
    mvsplat_near: float,
    mvsplat_far: float,
    bridge: Optional["MVSplatPriorBridge"],
    hint_confidence_mode: str = "binary",
    mvsplat_adaptive_depth: bool = False,
    mvsplat_reference_baseline: float = 1.0,
    mvsplat_depth_scale_min: float = 0.5,
    mvsplat_depth_scale_max: float = 2.0,
    mvsplat_depth_adaptation_lower_ratio: float = 0.0,
    mvsplat_depth_adaptation_upper_ratio: float = float("inf"),
    pose_noise_translation_std: float = 0.0,
    pose_noise_rotation_deg_std: float = 0.0,
    pose_noise_probability: float = 1.0,
    pose_noise_generator: Optional[torch.Generator] = None,
    pose_residual_bank: Optional[torch.Tensor] = None,
    pose_residual_scale: float = 1.0,
    prepared_input_poses_c2w: Optional[torch.Tensor] = None,
    debug_collector: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[torch.Tensor], float]:
    extra_channels = max(in_chans - 3, 0)
    if extra_channels <= 0 or prior_source == "none":
        return None, 0.0

    image_hw = tuple(views[0]["img"].shape[-2:])  # type: ignore[index]
    intrinsics = torch.stack([view["camera_intrinsics"] for view in views], dim=1)  # type: ignore[index]
    if hint_confidence_mode not in {"binary", "continuous", "mask_confidence"}:
        raise ValueError(
            "hint_confidence_mode must be 'binary', 'continuous', or "
            f"'mask_confidence', got {hint_confidence_mode}"
        )
    expected_pose_shape = (
        views[0]["img"].shape[0],  # type: ignore[index]
        len(views),
        4,
        4,
    )
    if prepared_input_poses_c2w is None:
        poses_c2w = prepare_nav3r_input_poses(
            views,
            pose_noise_translation_std=pose_noise_translation_std,
            pose_noise_rotation_deg_std=pose_noise_rotation_deg_std,
            pose_noise_probability=pose_noise_probability,
            pose_noise_generator=pose_noise_generator,
            pose_residual_bank=pose_residual_bank,
            pose_residual_scale=pose_residual_scale,
        )
    else:
        poses_c2w = prepared_input_poses_c2w
        if tuple(poses_c2w.shape) != expected_pose_shape:
            raise ValueError(
                "prepared_input_poses_c2w must have shape "
                f"{expected_pose_shape}, got {tuple(poses_c2w.shape)}"
            )
    hint_views = [
        {**view, "camera_pose": poses_c2w[:, view_idx]}
        for view_idx, view in enumerate(views)
    ]
    if debug_collector is not None:
        debug_collector["effective_input_poses_c2w"] = poses_c2w

    if prior_source == "mvsplat":
        if bridge is None:
            raise ValueError("bridge must be provided when prior_source='mvsplat'")
        sparse_points, point_weights = collect_mvsplat_sparse_points(
            views=hint_views,
            anchor_indices=anchor_indices,
            anchor_overlap_min=anchor_overlap_min,
            anchor_overlap_points=anchor_overlap_points,
            anchor_eval_candidates=anchor_eval_candidates,
            bridge=bridge,
            mvsplat_resolution_hw=mvsplat_resolution_hw,
            mvsplat_near=mvsplat_near,
            mvsplat_far=mvsplat_far,
            mvsplat_adaptive_depth=mvsplat_adaptive_depth,
            mvsplat_reference_baseline=mvsplat_reference_baseline,
            mvsplat_depth_scale_min=mvsplat_depth_scale_min,
            mvsplat_depth_scale_max=mvsplat_depth_scale_max,
            mvsplat_depth_adaptation_lower_ratio=mvsplat_depth_adaptation_lower_ratio,
            mvsplat_depth_adaptation_upper_ratio=mvsplat_depth_adaptation_upper_ratio,
            min_point_weight=min_point_weight,
            max_points=max_points,
            point_outlier_quantile=point_outlier_quantile,
            debug_collector=debug_collector,
        )
        if debug_collector is not None:
            debug_collector["sparse_points_per_batch"] = sparse_points
            debug_collector["point_weights_per_batch"] = point_weights
        depth_hints, depth_masks, depth_confidence = build_depth_hints_from_sparse_points_batch(
            sparse_points_per_batch=sparse_points,
            poses_c2w=poses_c2w,
            intrinsics=intrinsics,
            image_hw=image_hw,  # type: ignore[arg-type]
            point_weights_per_batch=point_weights,
            min_weight=min_point_weight,
            return_confidence=True,
        )
    elif prior_source == "gt":
        sparse_points = collect_gt_sparse_points(
            views=hint_views,
            anchor_indices=anchor_indices,
            max_points=max_points,
            anchor_overlap_min=anchor_overlap_min,
            anchor_overlap_points=anchor_overlap_points,
            anchor_eval_candidates=anchor_eval_candidates,
            point_outlier_quantile=point_outlier_quantile,
        )
        if debug_collector is not None:
            debug_collector["sparse_points_per_batch"] = sparse_points
            debug_collector["point_weights_per_batch"] = None
        depth_hints, depth_masks, depth_confidence = build_depth_hints_from_sparse_points_batch(
            sparse_points_per_batch=sparse_points,
            poses_c2w=poses_c2w,
            intrinsics=intrinsics,
            image_hw=image_hw,  # type: ignore[arg-type]
            return_confidence=True,
        )
    else:
        raise ValueError(f"Unsupported prior_source: {prior_source}")

    depth_hints = depth_hints.float()
    depth_masks_bool = depth_masks.bool()
    hint_coverage = depth_masks_bool.float().mean().item()
    depth_masks = depth_masks_bool.float()
    e4_intervention = os.environ.get("NAV3R_E4_CONFIDENCE_INTERVENTION", "none")
    e4_audit_path = os.environ.get("NAV3R_E4_CONFIDENCE_AUDIT_JSONL")
    if e4_intervention != "none" or e4_audit_path:
        if int(in_chans) != 6 or hint_confidence_mode != "mask_confidence":
            raise ValueError(
                "E4 confidence intervention requires in_chans=6 and "
                "hint_confidence_mode=mask_confidence"
            )
        depth_confidence, e4_audit = intervene_confidence_channel(
            depth_confidence,
            depth_masks_bool,
            intervention=e4_intervention,
            global_constant=float(os.environ.get("NAV3R_E4_CONFIDENCE_CONSTANT", "0.5")),
            shuffle_seed=int(os.environ.get("NAV3R_E4_CONFIDENCE_SHUFFLE_SEED", "20260831")),
        )
        if debug_collector is not None:
            debug_collector["e4_confidence_intervention"] = e4_audit
        if e4_audit_path:
            audit_path = Path(e4_audit_path)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as audit_stream:
                audit_stream.write(json.dumps(e4_audit, sort_keys=True) + "\n")
    if hint_confidence_mode == "binary":
        hint_aux = depth_masks
    elif hint_confidence_mode == "continuous":
        hint_aux = depth_confidence
    else:
        hint_aux = torch.cat([depth_masks, depth_confidence], dim=2)
    if debug_collector is not None:
        valid_confidence = depth_confidence[depth_masks_bool]
        debug_collector["hint_confidence_mean"] = (
            float(valid_confidence.float().mean().cpu())
            if valid_confidence.numel() > 0
            else 0.0
        )
        debug_collector["hint_confidence_map"] = depth_confidence

    if extra_channels == 1:
        return depth_hints, hint_coverage

    hint_channels = torch.cat([depth_hints, hint_aux.float()], dim=2)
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

    return hint_channels[:, :, :extra_channels], hint_coverage
