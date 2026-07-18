from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file

from nav3r.bridge.hints import build_depth_hints_from_sparse_points_batch

if TYPE_CHECKING:
    from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge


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
        if keep_w.any():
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
    min_point_weight: float,
    max_points: int,
    anchor_overlap_min: float = 0.18,
    anchor_overlap_points: int = 4096,
    anchor_eval_candidates: int = 16,
    point_outlier_quantile: float = 0.995,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    batch_size = views[0]["img"].shape[0]  # type: ignore[index]

    sparse_points_per_batch: List[torch.Tensor] = []
    point_weights_per_batch: List[torch.Tensor] = []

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

    return sparse_points_per_batch, point_weights_per_batch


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
    bridge: Optional["MVSplatPriorBridge"],
    debug_collector: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[torch.Tensor], float]:
    extra_channels = max(in_chans - 3, 0)
    if extra_channels <= 0 or prior_source == "none":
        return None, 0.0

    image_hw = tuple(views[0]["img"].shape[-2:])  # type: ignore[index]
    poses_c2w = torch.stack([view["camera_pose"] for view in views], dim=1)  # type: ignore[index]
    intrinsics = torch.stack([view["camera_intrinsics"] for view in views], dim=1)  # type: ignore[index]

    if prior_source == "mvsplat":
        if bridge is None:
            raise ValueError("bridge must be provided when prior_source='mvsplat'")
        sparse_points, point_weights = collect_mvsplat_sparse_points(
            views=views,
            anchor_indices=anchor_indices,
            anchor_overlap_min=anchor_overlap_min,
            anchor_overlap_points=anchor_overlap_points,
            anchor_eval_candidates=anchor_eval_candidates,
            bridge=bridge,
            mvsplat_resolution_hw=mvsplat_resolution_hw,
            min_point_weight=min_point_weight,
            max_points=max_points,
            point_outlier_quantile=point_outlier_quantile,
        )
        if debug_collector is not None:
            debug_collector["sparse_points_per_batch"] = sparse_points
            debug_collector["point_weights_per_batch"] = point_weights
        depth_hints, depth_masks = build_depth_hints_from_sparse_points_batch(
            sparse_points_per_batch=sparse_points,
            poses_c2w=poses_c2w,
            intrinsics=intrinsics,
            image_hw=image_hw,  # type: ignore[arg-type]
            point_weights_per_batch=point_weights,
            min_weight=min_point_weight,
        )
    elif prior_source == "gt":
        sparse_points = collect_gt_sparse_points(
            views=views,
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
        depth_hints, depth_masks = build_depth_hints_from_sparse_points_batch(
            sparse_points_per_batch=sparse_points,
            poses_c2w=poses_c2w,
            intrinsics=intrinsics,
            image_hw=image_hw,  # type: ignore[arg-type]
        )
    else:
        raise ValueError(f"Unsupported prior_source: {prior_source}")

    depth_hints = depth_hints.float()
    depth_masks = depth_masks.float()
    hint_coverage = depth_masks.mean().item()

    if extra_channels == 1:
        return depth_hints, hint_coverage

    hint_channels = torch.cat([depth_hints, depth_masks], dim=2)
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
