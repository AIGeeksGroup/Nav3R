from __future__ import annotations

from typing import Optional, Tuple, Union

import torch


def scale_intrinsics(
    intrinsics: torch.Tensor,
    src_hw: Tuple[int, int],
    dst_hw: Tuple[int, int],
) -> torch.Tensor:
    """Scale pixel-space intrinsics from src image size to dst image size."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    scale_x = float(dst_w) / float(src_w)
    scale_y = float(dst_h) / float(src_h)

    out = intrinsics.clone()
    out[..., 0, 0] *= scale_x
    out[..., 1, 1] *= scale_y
    out[..., 0, 2] *= scale_x
    out[..., 1, 2] *= scale_y
    return out


def _make_pixel_grid(
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_x, grid_y


def unproject_depth_to_world(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    pose_c2w: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Unproject a depth map into world-space points.

    Args:
        depth: [H, W] metric depth map in camera space.
        intrinsics: [3, 3] pixel-space camera intrinsics.
        pose_c2w: [4, 4] camera-to-world matrix.
        valid_mask: Optional [H, W] boolean mask.

    Returns:
        points_world: [N, 3] world-space points.
    """
    if depth.ndim != 2:
        raise ValueError(f"Expected depth as [H, W], got shape {tuple(depth.shape)}")

    h, w = depth.shape
    device = depth.device
    dtype = depth.dtype

    grid_x, grid_y = _make_pixel_grid(h, w, device, dtype)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    z = depth
    x = (grid_x - cx) * z / fx
    y = (grid_y - cy) * z / fy
    points_cam = torch.stack([x, y, z], dim=-1)

    mask = torch.isfinite(z) & (z > 0)
    if valid_mask is not None:
        mask = mask & valid_mask.bool()

    if not mask.any():
        return torch.empty((0, 3), device=device, dtype=dtype)

    points_cam = points_cam[mask]
    ones = torch.ones((points_cam.shape[0], 1), device=device, dtype=dtype)
    points_cam_h = torch.cat([points_cam, ones], dim=-1)

    points_world_h = (pose_c2w @ points_cam_h.t()).t()
    return points_world_h[:, :3]


def build_sparse_points_from_depth(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
    pose_c2w: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    max_points: Optional[int] = None,
) -> torch.Tensor:
    """Build sparse world points from one depth map with optional downsampling."""
    points_world = unproject_depth_to_world(
        depth=depth,
        intrinsics=intrinsics,
        pose_c2w=pose_c2w,
        valid_mask=valid_mask,
    )
    if max_points is None or points_world.shape[0] <= max_points:
        return points_world

    keep_idx = torch.linspace(
        0,
        points_world.shape[0] - 1,
        steps=max_points,
        device=points_world.device,
    ).long()
    return points_world[keep_idx]


def project_points_world(
    points_world: torch.Tensor,
    intrinsics: torch.Tensor,
    pose_c2w: torch.Tensor,
    image_hw: Tuple[int, int],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Project world points into a camera view.

    Returns:
        uv: [N, 2] projected pixel coordinates.
        depth: [N] depth in current camera.
        valid: [N] boolean mask of points inside the image and in front of camera.
    """
    if points_world.ndim != 2 or points_world.shape[-1] != 3:
        raise ValueError(
            f"Expected points_world as [N, 3], got shape {tuple(points_world.shape)}"
        )

    h, w = image_hw
    device = points_world.device
    dtype = points_world.dtype

    if points_world.shape[0] == 0:
        return (
            torch.empty((0, 2), device=device, dtype=dtype),
            torch.empty((0,), device=device, dtype=dtype),
            torch.empty((0,), device=device, dtype=torch.bool),
        )

    # Run geometry in fp32/fp64 to avoid bf16/fp16 inverse failures under mixed precision.
    compute_dtype = torch.float64 if (
        points_world.dtype == torch.float64
        or intrinsics.dtype == torch.float64
        or pose_c2w.dtype == torch.float64
    ) else torch.float32

    points_world_f = points_world.to(dtype=compute_dtype)
    intrinsics_f = intrinsics.to(dtype=compute_dtype)
    pose_c2w_f = pose_c2w.to(dtype=compute_dtype)

    ones = torch.ones((points_world_f.shape[0], 1), device=device, dtype=compute_dtype)
    points_world_h = torch.cat([points_world_f, ones], dim=-1)

    pose_w2c = torch.linalg.inv(pose_c2w_f)
    points_cam_h = (pose_w2c @ points_world_h.t()).t()
    points_cam = points_cam_h[:, :3]
    depth = points_cam[:, 2]

    valid = torch.isfinite(depth) & (depth > eps)
    if valid.any():
        xy_h = (intrinsics_f @ points_cam.t()).t()
        u = xy_h[:, 0] / (xy_h[:, 2] + eps)
        v = xy_h[:, 1] / (xy_h[:, 2] + eps)
    else:
        u = torch.zeros_like(depth)
        v = torch.zeros_like(depth)

    valid = valid & torch.isfinite(u) & torch.isfinite(v)
    valid = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    uv = torch.stack([u, v], dim=-1)
    return uv, depth, valid


def rasterize_sparse_depth(
    points_world: torch.Tensor,
    intrinsics: torch.Tensor,
    pose_c2w: torch.Tensor,
    image_hw: Tuple[int, int],
    point_weights: Optional[torch.Tensor] = None,
    min_weight: Optional[float] = None,
    return_confidence: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """
    Rasterize sparse world points into a sparse depth map for one camera.

    Returns:
        depth_hint: [H, W], zero where no projected point exists.
        valid_mask: [H, W], True where depth_hint is valid.
        confidence: optional [H, W] weight of the nearest rasterized point.
    """
    h, w = image_hw
    device = points_world.device
    dtype = points_world.dtype

    compute_dtype = torch.float64 if (
        points_world.dtype == torch.float64
        or intrinsics.dtype == torch.float64
        or pose_c2w.dtype == torch.float64
    ) else torch.float32

    depth_hint_flat = torch.full(
        (h * w,), float("inf"), device=device, dtype=compute_dtype
    )
    confidence_flat = torch.zeros((h * w,), device=device, dtype=compute_dtype)

    uv, depth, valid = project_points_world(
        points_world=points_world,
        intrinsics=intrinsics,
        pose_c2w=pose_c2w,
        image_hw=image_hw,
    )

    if point_weights is not None:
        if point_weights.shape[0] != points_world.shape[0]:
            raise ValueError(
                "point_weights length must match number of points: "
                f"{point_weights.shape[0]} vs {points_world.shape[0]}"
            )
        valid = valid & torch.isfinite(point_weights)
        if min_weight is not None:
            valid = valid & (point_weights > min_weight)

    if valid.any():
        uv_valid = uv[valid].to(dtype=compute_dtype)
        depth_valid = depth[valid].to(dtype=compute_dtype)
        confidence_valid = (
            point_weights[valid].to(dtype=compute_dtype).clamp(0.0, 1.0)
            if point_weights is not None
            else torch.ones_like(depth_valid)
        )

        # Use floor for deterministic pixel assignment, then re-check bounds.
        u = torch.floor(uv_valid[:, 0]).to(torch.long)
        v = torch.floor(uv_valid[:, 1]).to(torch.long)
        in_bounds = (
            (u >= 0)
            & (u < w)
            & (v >= 0)
            & (v < h)
            & torch.isfinite(depth_valid)
            & (depth_valid > 0)
        )

        if in_bounds.any():
            u = u[in_bounds]
            v = v[in_bounds]
            depth_valid = depth_valid[in_bounds]
            confidence_valid = confidence_valid[in_bounds]
            linear_idx = v * w + u
            linear_in_bounds = (linear_idx >= 0) & (linear_idx < h * w)

            if linear_in_bounds.any():
                linear_idx = linear_idx[linear_in_bounds]
                depth_valid = depth_valid[linear_in_bounds]
                confidence_valid = confidence_valid[linear_in_bounds]

                # Prefer the nearest point for each pixel.
                if hasattr(depth_hint_flat, "scatter_reduce_"):
                    depth_hint_flat.scatter_reduce_(
                        0,
                        linear_idx,
                        depth_valid,
                        reduce="amin",
                        include_self=True,
                    )
                else:
                    # Older torch fallback.
                    for idx, z in zip(linear_idx.tolist(), depth_valid.tolist()):
                        if z < depth_hint_flat[idx]:
                            depth_hint_flat[idx] = z

                if return_confidence:
                    nearest = torch.isclose(
                        depth_valid,
                        depth_hint_flat[linear_idx],
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    nearest_idx = linear_idx[nearest]
                    nearest_confidence = confidence_valid[nearest]
                    if nearest_idx.numel() > 0:
                        if hasattr(confidence_flat, "scatter_reduce_"):
                            confidence_flat.scatter_reduce_(
                                0,
                                nearest_idx,
                                nearest_confidence,
                                reduce="amax",
                                include_self=True,
                            )
                        else:
                            for idx, weight in zip(
                                nearest_idx.tolist(), nearest_confidence.tolist()
                            ):
                                if weight > confidence_flat[idx]:
                                    confidence_flat[idx] = weight

    valid_mask = torch.isfinite(depth_hint_flat)
    depth_hint_flat = torch.where(
        valid_mask, depth_hint_flat, torch.zeros_like(depth_hint_flat)
    )

    depth_hint = depth_hint_flat.view(h, w).to(dtype=dtype)
    valid_mask = valid_mask.view(h, w)
    if return_confidence:
        confidence = confidence_flat.view(h, w).to(dtype=dtype)
        confidence = torch.where(valid_mask, confidence, torch.zeros_like(confidence))
        return depth_hint, valid_mask, confidence
    return depth_hint, valid_mask
