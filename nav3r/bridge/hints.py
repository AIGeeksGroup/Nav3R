from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

from .geometry import rasterize_sparse_depth


def build_depth_hints_from_sparse_points_batch(
    sparse_points_per_batch: Sequence[torch.Tensor],
    poses_c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    image_hw: Tuple[int, int],
    point_weights_per_batch: Optional[Sequence[torch.Tensor]] = None,
    min_weight: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build sparse depth hints for all frames in a batch.

    Args:
        sparse_points_per_batch: length-B list, each element [N_i, 3].
        poses_c2w: [B, S, 4, 4].
        intrinsics: [B, S, 3, 3].
        image_hw: (H, W) output hint resolution.
        point_weights_per_batch: optional length-B list, each element [N_i].
        min_weight: optional threshold applied if weights are provided.

    Returns:
        depth_hints: [B, S, 1, H, W].
        depth_hint_masks: [B, S, 1, H, W].
    """
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected poses_c2w as [B, S, 4, 4], got {poses_c2w.shape}")
    if intrinsics.ndim != 4 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(
            f"Expected intrinsics as [B, S, 3, 3], got {intrinsics.shape}"
        )

    bsz, seq_len = poses_c2w.shape[:2]
    if len(sparse_points_per_batch) != bsz:
        raise ValueError(
            "sparse_points_per_batch length must match batch size: "
            f"{len(sparse_points_per_batch)} vs {bsz}"
        )

    if point_weights_per_batch is not None and len(point_weights_per_batch) != bsz:
        raise ValueError(
            "point_weights_per_batch length must match batch size: "
            f"{len(point_weights_per_batch)} vs {bsz}"
        )

    h, w = image_hw
    device = poses_c2w.device
    dtype = poses_c2w.dtype

    depth_hints = torch.zeros((bsz, seq_len, 1, h, w), device=device, dtype=dtype)
    depth_masks = torch.zeros((bsz, seq_len, 1, h, w), device=device, dtype=torch.bool)

    for b_idx in range(bsz):
        sparse_points = sparse_points_per_batch[b_idx]
        point_weights = None
        if point_weights_per_batch is not None:
            point_weights = point_weights_per_batch[b_idx]

        # Ensure points are on the same device/dtype as current training step.
        sparse_points = sparse_points.to(device=device, dtype=dtype, non_blocking=True)
        if point_weights is not None:
            point_weights = point_weights.to(
                device=device, dtype=dtype, non_blocking=True
            )

        for s_idx in range(seq_len):
            hint, mask = rasterize_sparse_depth(
                points_world=sparse_points,
                intrinsics=intrinsics[b_idx, s_idx],
                pose_c2w=poses_c2w[b_idx, s_idx],
                image_hw=image_hw,
                point_weights=point_weights,
                min_weight=min_weight,
            )
            depth_hints[b_idx, s_idx, 0] = hint
            depth_masks[b_idx, s_idx, 0] = mask

    return depth_hints, depth_masks

