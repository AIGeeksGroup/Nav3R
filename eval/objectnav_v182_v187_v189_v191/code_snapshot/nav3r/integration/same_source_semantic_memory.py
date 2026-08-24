"""Causal semantic lifting from MTU3D's own RGB perception into ZPlusM points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


def instance_pool_and_broadcast_patch_features(
    patch_features: torch.Tensor,
    group_ids: np.ndarray | torch.Tensor,
    *,
    output_size: Optional[tuple[int, int]] = None,
) -> torch.Tensor:
    """Pool frozen DINO patches by FastSAM instance and broadcast to pixels.

    ``patch_features`` is the exact frozen feature map already computed by
    MTU3D for one RGB observation.  ``group_ids`` is its same-frame FastSAM
    assignment (``-1`` means unassigned).  No target category or navigation
    annotation enters this operation.
    """

    if patch_features.ndim != 3:
        raise ValueError("Patch features must be [C,H,W] or [H,W,C]")
    groups = torch.as_tensor(group_ids, device=patch_features.device, dtype=torch.long)
    if groups.ndim != 2:
        raise ValueError("FastSAM group IDs must be [H,W]")
    # DINOv2-L is channel-first in the MTU3D online implementation.  Support
    # channel-last test fixtures without guessing when dimensions are equal.
    if patch_features.shape[1:] == groups.shape:
        channel_first = patch_features
    elif patch_features.shape[:2] == groups.shape:
        channel_first = patch_features.permute(2, 0, 1)
    else:
        channel_first = patch_features
    dense = F.interpolate(
        channel_first.unsqueeze(0).float(),
        size=tuple(int(v) for v in groups.shape),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).permute(1, 2, 0)
    flat_dense = dense.reshape(-1, dense.shape[-1])
    flat_groups = groups.reshape(-1)
    assigned = flat_groups >= 0
    semantic = flat_dense.clone()
    if bool(assigned.any()):
        unique_groups, inverse = torch.unique(
            flat_groups[assigned], sorted=True, return_inverse=True
        )
        sums = torch.zeros(
            (len(unique_groups), flat_dense.shape[-1]),
            dtype=flat_dense.dtype,
            device=flat_dense.device,
        )
        sums.index_add_(0, inverse, flat_dense[assigned])
        counts = torch.bincount(inverse, minlength=len(unique_groups)).clamp_min(1)
        pooled = sums / counts.unsqueeze(-1).to(sums.dtype)
        semantic[assigned] = pooled[inverse]
    semantic = semantic.reshape(*groups.shape, flat_dense.shape[-1])
    if output_size is not None and tuple(output_size) != tuple(groups.shape):
        semantic = F.interpolate(
            semantic.permute(2, 0, 1).unsqueeze(0),
            size=tuple(int(v) for v in output_size),
            mode="nearest",
        ).squeeze(0).permute(1, 2, 0)
    return semantic.to(patch_features.dtype)


@dataclass
class SemanticVoxelSnapshot:
    points: np.ndarray
    colors: np.ndarray
    confidence: np.ndarray
    semantic_features: np.ndarray
    observation_count: np.ndarray
    age: np.ndarray


class CausalSemanticVoxelMemory:
    """Confidence-selected geometry with accumulated same-source semantics."""

    def __init__(
        self,
        *,
        voxel_m: float,
        maximum_points: int,
        semantic_dim: int,
    ) -> None:
        if voxel_m <= 0 or maximum_points < 1 or semantic_dim < 1:
            raise ValueError("Voxel size, capacity, and semantic dimension must be positive")
        self.voxel_m = float(voxel_m)
        self.maximum_points = int(maximum_points)
        self.semantic_dim = int(semantic_dim)
        self.reset()

    def reset(self) -> None:
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)
        self.semantic_features = np.empty(
            (0, self.semantic_dim), dtype=np.float16
        )
        self.semantic_weight = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0

    def merge(
        self,
        *,
        points: np.ndarray,
        colors: np.ndarray,
        confidence: np.ndarray,
        semantic_features: np.ndarray,
    ) -> SemanticVoxelSnapshot:
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.uint8)
        confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
        semantic_features = np.asarray(semantic_features, dtype=np.float32)
        count = len(points)
        if points.shape != (count, 3) or colors.shape != (count, 3):
            raise ValueError("Point/color arrays must be aligned [N,3]")
        if confidence.shape != (count,):
            raise ValueError("Confidence must be aligned [N]")
        if semantic_features.shape != (count, self.semantic_dim):
            raise ValueError(
                f"Semantic features must be [N,{self.semantic_dim}]"
            )
        finite = (
            np.isfinite(points).all(axis=1)
            & np.isfinite(confidence)
            & np.isfinite(semantic_features).all(axis=1)
        )
        points = points[finite]
        colors = colors[finite]
        confidence = confidence[finite]
        semantic_features = semantic_features[finite]
        new_weight = np.maximum(confidence, 1.0e-6)
        new_count = np.ones(len(points), dtype=np.float32)
        new_last = np.full(len(points), self.step, dtype=np.int64)

        all_points = np.concatenate((self.points, points), axis=0)
        all_colors = np.concatenate((self.colors, colors), axis=0)
        all_confidence = np.concatenate((self.confidence, confidence), axis=0)
        all_semantic = np.concatenate(
            (self.semantic_features.astype(np.float32), semantic_features), axis=0
        )
        all_weight = np.concatenate((self.semantic_weight, new_weight), axis=0)
        all_count = np.concatenate((self.observation_count, new_count), axis=0)
        all_last = np.concatenate((self.last_observed_step, new_last), axis=0)
        if not len(all_points):
            self.step += 1
            return self.snapshot()

        grid = np.floor(all_points / self.voxel_m).astype(np.int64)
        unique_grid, inverse = np.unique(grid, axis=0, return_inverse=True)
        voxel_count = len(unique_grid)
        semantic_sum = np.zeros((voxel_count, self.semantic_dim), dtype=np.float32)
        weight_sum = np.zeros(voxel_count, dtype=np.float32)
        observation_sum = np.zeros(voxel_count, dtype=np.float32)
        last_observed = np.full(voxel_count, -1, dtype=np.int64)
        np.add.at(semantic_sum, inverse, all_semantic * all_weight[:, None])
        np.add.at(weight_sum, inverse, all_weight)
        np.add.at(observation_sum, inverse, all_count)
        np.maximum.at(last_observed, inverse, all_last)
        semantic_mean = semantic_sum / np.maximum(weight_sum[:, None], 1.0e-6)

        # Geometry remains the highest-confidence observation in each voxel.
        quality_order = np.argsort(-all_confidence, kind="stable")
        ordered_inverse = inverse[quality_order]
        _, first = np.unique(ordered_inverse, return_index=True)
        representative = quality_order[first]
        representative_voxel = inverse[representative]
        if len(representative) > self.maximum_points:
            keep = np.argsort(
                -all_confidence[representative], kind="stable"
            )[: self.maximum_points]
            representative = representative[keep]
            representative_voxel = representative_voxel[keep]
        order = np.lexsort(
            (
                grid[representative, 2],
                grid[representative, 1],
                grid[representative, 0],
            )
        )
        representative = representative[order]
        representative_voxel = representative_voxel[order]
        self.points = all_points[representative]
        self.colors = all_colors[representative]
        self.confidence = all_confidence[representative]
        self.semantic_features = semantic_mean[representative_voxel].astype(np.float16)
        self.semantic_weight = weight_sum[representative_voxel]
        self.observation_count = observation_sum[representative_voxel]
        self.last_observed_step = last_observed[representative_voxel]
        self.step += 1
        return self.snapshot()

    def snapshot(self) -> SemanticVoxelSnapshot:
        age = (self.step - 1 - self.last_observed_step).clip(min=0).astype(np.float32)
        return SemanticVoxelSnapshot(
            points=self.points,
            colors=self.colors,
            confidence=self.confidence,
            semantic_features=self.semantic_features,
            observation_count=self.observation_count,
            age=age,
        )
