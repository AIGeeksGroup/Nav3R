from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from stream3r.models.components.utils.pose_enc import pose_encoding_to_extri_intri


def deterministic_median(values: torch.Tensor, dim: int) -> torch.Tensor:
    """Return ``torch.median(..., dim).values`` deterministically on CUDA.

    CUDA's median-with-dimension kernel also produces indices and is rejected
    when deterministic algorithms are enabled. Sorting and selecting the lower
    middle element preserves ``torch.median`` value semantics and supports a
    deterministic backward pass.
    """
    if values.shape[dim] == 0:
        raise ValueError("Cannot take the median of an empty dimension")
    sorted_values = torch.sort(values, dim=dim).values
    return sorted_values.select(dim, (values.shape[dim] - 1) // 2)


def _as_homogeneous(poses: torch.Tensor) -> torch.Tensor:
    if poses.shape[-2:] == (4, 4):
        return poses
    if poses.shape[-2:] != (3, 4):
        raise ValueError(f"Expected [...,3,4] or [...,4,4], got {tuple(poses.shape)}")
    bottom = torch.zeros(*poses.shape[:-2], 1, 4, device=poses.device, dtype=poses.dtype)
    bottom[..., 0, 3] = 1.0
    return torch.cat([poses, bottom], dim=-2)


def points_to_first_camera_frame(
    world_points: torch.Tensor,
    poses_c2w: torch.Tensor,
) -> torch.Tensor:
    """Remove only the unavoidable global SE(3) gauge from world points.

    Unlike the legacy reconstruction criterion, this transform does not
    rescale the prediction or remove an independently estimated depth shift.
    Predicted and ground-truth clouds can therefore be compared in their own
    first-camera coordinate systems while preserving metric scale, relative
    pose error, and depth bias.
    """
    if world_points.ndim < 4 or world_points.shape[-1] != 3:
        raise ValueError("world_points must be [B,S,...,3]")
    poses = _as_homogeneous(poses_c2w)
    if poses.ndim != 4 or world_points.shape[:2] != poses.shape[:2]:
        raise ValueError("world_points and poses_c2w must share [B,S]")

    anchor_w2c = torch.linalg.inv(poses[:, 0].float()).to(world_points.dtype)
    flat = world_points.reshape(world_points.shape[0], -1, 3)
    anchored = torch.einsum("bij,bnj->bni", anchor_w2c[:, :3, :3], flat)
    anchored = anchored + anchor_w2c[:, None, :3, 3]
    return anchored.reshape_as(world_points)


def pose_encoding_to_c2w(pose_encoding: torch.Tensor) -> torch.Tensor:
    pred_w2c, _ = pose_encoding_to_extri_intri(
        pose_encoding, image_size_hw=None, build_intrinsics=False
    )
    return torch.linalg.inv(_as_homogeneous(pred_w2c.float()))


def depth_pose_to_world_points(
    pred_depth: torch.Tensor,
    pred_pose_encoding: torch.Tensor,
) -> torch.Tensor:
    """Differentiably reproduce the evaluator's depth/pose point cloud.

    The reconstruction evaluator does not score the model's separate point-map
    head. It unprojects ``depth`` with the decoded camera intrinsics/extrinsics.
    Keeping the same construction in the training loss prevents optimizing a
    proxy output that is not used by the acceptance metric.
    """
    depth = pred_depth.squeeze(-1) if pred_depth.ndim == 5 and pred_depth.shape[-1] == 1 else pred_depth
    if depth.ndim != 4:
        raise ValueError("pred_depth must be [B,S,H,W] or [B,S,H,W,1]")
    if pred_pose_encoding.ndim != 3 or pred_pose_encoding.shape[-1] != 9:
        raise ValueError("pred_pose_encoding must be [B,S,9]")
    if depth.shape[:2] != pred_pose_encoding.shape[:2]:
        raise ValueError("Depth and pose batch/sequence dimensions must match")

    height, width = depth.shape[-2:]
    pred_w2c, intrinsics = pose_encoding_to_extri_intri(
        pred_pose_encoding.float(), image_size_hw=(height, width)
    )
    pred_c2w = torch.linalg.inv(_as_homogeneous(pred_w2c.float()))
    dtype = depth.dtype
    yy, xx = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=dtype),
        torch.arange(width, device=depth.device, dtype=dtype),
        indexing="ij",
    )
    fx = intrinsics[..., 0, 0].to(dtype)[..., None, None]
    fy = intrinsics[..., 1, 1].to(dtype)[..., None, None]
    cx = intrinsics[..., 0, 2].to(dtype)[..., None, None]
    cy = intrinsics[..., 1, 2].to(dtype)[..., None, None]
    cam_points = torch.stack(
        (
            (xx - cx) * depth / fx.clamp_min(1e-6),
            (yy - cy) * depth / fy.clamp_min(1e-6),
            depth,
        ),
        dim=-1,
    )
    rotation = pred_c2w[..., :3, :3].to(dtype)
    translation = pred_c2w[..., :3, 3].to(dtype)
    return torch.einsum("bsij,bshwj->bshwi", rotation, cam_points) + translation[
        :, :, None, None, :
    ]


def _local_steps(poses_c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    centers = poses_c2w[..., :3, 3]
    rotations = poses_c2w[..., :3, :3]
    world_step = centers[:, 1:] - centers[:, :-1]
    local_step = torch.einsum(
        "bsji,bsj->bsi", rotations[:, :-1], world_step
    )
    relative_rotation = torch.matmul(
        rotations[:, :-1].transpose(-1, -2), rotations[:, 1:]
    )
    return local_step, relative_rotation


def _rotation_geodesic(rotation_error: torch.Tensor) -> torch.Tensor:
    cosine = (
        torch.diagonal(rotation_error, dim1=-2, dim2=-1).sum(-1) - 1.0
    ) / 2.0
    skew_vector = torch.stack(
        (
            rotation_error[..., 2, 1] - rotation_error[..., 1, 2],
            rotation_error[..., 0, 2] - rotation_error[..., 2, 0],
            rotation_error[..., 1, 0] - rotation_error[..., 0, 1],
        ),
        dim=-1,
    )
    sine = 0.5 * torch.linalg.norm(skew_vector, dim=-1)
    return torch.atan2(sine, cosine.clamp(-1.0, 1.0))


def global_pose_consistency_loss(
    pred_pose_encoding: torch.Tensor,
    gt_poses_c2w: torch.Tensor,
    *,
    scale_drift_weight: float = 1.0,
    global_scale_weight: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Scale-invariant relative trajectory loss in each camera's local frame."""
    if scale_drift_weight < 0:
        raise ValueError("scale_drift_weight must be non-negative")
    if global_scale_weight < 0:
        raise ValueError("global_scale_weight must be non-negative")
    if pred_pose_encoding.ndim != 3 or pred_pose_encoding.shape[-1] != 9:
        raise ValueError("pred_pose_encoding must be [B,S,9]")
    gt = _as_homogeneous(gt_poses_c2w.float())
    pred = pose_encoding_to_c2w(pred_pose_encoding)
    if gt.shape[:2] != pred.shape[:2]:
        raise ValueError("Predicted and GT trajectory dimensions must match")
    if pred.shape[1] < 2:
        zero = pred_pose_encoding.sum() * 0.0
        return {
            "translation": zero,
            "rotation": zero,
            "scale_drift": zero,
            "global_scale": zero,
            "total": zero,
        }

    pred_step, pred_relative_rotation = _local_steps(pred)
    gt_step, gt_relative_rotation = _local_steps(gt)
    pred_scale = pred_step.norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(1e-6)
    gt_scale = gt_step.norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(1e-6)
    translation = F.l1_loss(
        pred_step / pred_scale[..., None],
        gt_step / gt_scale[..., None],
    )
    rotation_error = torch.matmul(
        pred_relative_rotation.transpose(-1, -2), gt_relative_rotation
    )
    rotation = _rotation_geodesic(rotation_error).mean()
    log_step_ratio = torch.log(pred_step.norm(dim=-1).clamp_min(1e-6)) - torch.log(
        gt_step.norm(dim=-1).clamp_min(1e-6)
    )
    # Scale variation along a sequence bends or stretches a reconstructed room.
    # A single global scale may be ignored by monocular shape benchmarks, but
    # Nav3R needs metric geometry for later occupancy and motion decisions, so
    # it is exposed separately as ``global_scale`` below.
    scale_drift = torch.mean(
        torch.abs(log_step_ratio - log_step_ratio.mean(dim=1, keepdim=True))
    )
    global_scale = torch.mean(torch.abs(torch.log(pred_scale) - torch.log(gt_scale)))
    return {
        "translation": translation,
        "rotation": rotation,
        "scale_drift": scale_drift,
        "global_scale": global_scale,
        "total": (
            translation
            + rotation
            + scale_drift_weight * scale_drift
            + global_scale_weight * global_scale
        ),
    }


def point_coverage_consistency_loss(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    max_points: int = 1024,
    normalization_mode: str = "evaluator",
    direction: str = "completion",
) -> torch.Tensor:
    """Chamfer-style loss that discourages incomplete or inaccurate geometry.

    ``pred_points`` and ``gt_points`` must already share a coordinate frame.
    The shift/scale normalization mirrors ``Regr3D_t_ScaleShiftInv`` used by
    the evaluator: remove each cloud's median Z shift, then normalize by the
    median radius around its coordinate-wise median. Sampling is deterministic
    so validation and repeated runs are comparable.

    ``completion`` preserves the historical GT-to-prediction objective.
    ``bidirectional`` averages it with prediction-to-GT distance so the loss
    mirrors the evaluator's Raw Completeness and Raw Accuracy directions.
    """
    if pred_points.shape != gt_points.shape or pred_points.ndim != 5:
        raise ValueError("pred_points and gt_points must share [B,S,H,W,3]")
    if pred_points.shape[-1] != 3 or valid_mask.shape != pred_points.shape[:-1]:
        raise ValueError("valid_mask must share the [B,S,H,W] point dimensions")
    if max_points < 32:
        raise ValueError("max_points must be at least 32")
    if normalization_mode not in {"origin_scale", "evaluator"}:
        raise ValueError(
            "normalization_mode must be 'origin_scale' or 'evaluator'"
        )
    if direction not in {"completion", "bidirectional"}:
        raise ValueError("direction must be 'completion' or 'bidirectional'")

    finite = torch.isfinite(pred_points).all(dim=-1) & torch.isfinite(gt_points).all(
        dim=-1
    )
    mask = valid_mask.bool() & finite
    losses: List[torch.Tensor] = []
    for batch_idx in range(pred_points.shape[0]):
        current = mask[batch_idx].reshape(-1)
        indices = torch.nonzero(current, as_tuple=False).squeeze(-1)
        if indices.numel() < 32:
            continue
        if indices.numel() > max_points:
            sample_positions = torch.linspace(
                0,
                indices.numel() - 1,
                max_points,
                device=indices.device,
                dtype=torch.float32,
            ).round().long()
            indices = indices[sample_positions]
        pred = pred_points[batch_idx].reshape(-1, 3)[indices].float()
        gt = gt_points[batch_idx].reshape(-1, 3)[indices].float()
        if normalization_mode == "origin_scale":
            pred_scale = pred.norm(dim=-1).median().clamp_min(1e-6)
            gt_scale = gt.norm(dim=-1).median().clamp_min(1e-6)
        else:
            pred_shift = torch.stack(
                (pred.new_zeros(()), pred.new_zeros(()), pred[:, 2].median())
            )
            gt_shift = torch.stack(
                (gt.new_zeros(()), gt.new_zeros(()), gt[:, 2].median())
            )
            pred = pred - pred_shift
            gt = gt - gt_shift
            pred_center = deterministic_median(pred, dim=0)
            gt_center = deterministic_median(gt, dim=0)
            pred_scale = (pred - pred_center).norm(dim=-1).median().clamp_min(1e-6)
            gt_scale = (gt - gt_center).norm(dim=-1).median().clamp_min(1e-6)
        pred = pred / pred_scale
        gt = gt / gt_scale
        distances = torch.cdist(gt.unsqueeze(0), pred.unsqueeze(0)).squeeze(0)
        completion_term = distances.amin(dim=-1).mean()
        if direction == "bidirectional":
            accuracy_term = distances.amin(dim=0).mean()
            losses.append(0.5 * (completion_term + accuracy_term))
        else:
            losses.append(completion_term)
    if not losses:
        return pred_points.sum() * 0.0
    return torch.stack(losses).mean()


def surface_normal_consistency_loss(
    pred_points: torch.Tensor,
    gt_points: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Match local surface orientation using corresponding image neighborhoods."""
    if pred_points.shape != gt_points.shape or pred_points.shape[-1] != 3:
        raise ValueError("pred_points and gt_points must share [B,S,H,W,3]")
    if valid_mask.shape != pred_points.shape[:-1]:
        raise ValueError("valid_mask must match [B,S,H,W]")
    if pred_points.shape[-3] < 3 or pred_points.shape[-2] < 3:
        return pred_points.sum() * 0.0

    pred_dx = pred_points[..., 1:-1, 2:, :] - pred_points[..., 1:-1, :-2, :]
    pred_dy = pred_points[..., 2:, 1:-1, :] - pred_points[..., :-2, 1:-1, :]
    gt_dx = gt_points[..., 1:-1, 2:, :] - gt_points[..., 1:-1, :-2, :]
    gt_dy = gt_points[..., 2:, 1:-1, :] - gt_points[..., :-2, 1:-1, :]
    pred_normal = torch.cross(pred_dx, pred_dy, dim=-1)
    gt_normal = torch.cross(gt_dx, gt_dy, dim=-1)
    pred_norm = pred_normal.norm(dim=-1)
    gt_norm = gt_normal.norm(dim=-1)

    valid = (
        valid_mask[..., 1:-1, 1:-1]
        & valid_mask[..., 1:-1, 2:]
        & valid_mask[..., 1:-1, :-2]
        & valid_mask[..., 2:, 1:-1]
        & valid_mask[..., :-2, 1:-1]
        & torch.isfinite(pred_normal).all(dim=-1)
        & torch.isfinite(gt_normal).all(dim=-1)
        & (pred_norm > 1e-8)
        & (gt_norm > 1e-8)
    )
    if not valid.any():
        return pred_points.sum() * 0.0
    cosine = torch.sum(pred_normal * gt_normal, dim=-1) / (
        pred_norm * gt_norm
    ).clamp_min(1e-8)
    return (1.0 - cosine[valid].abs().clamp(max=1.0)).mean()


def depth_scale_consistency_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Penalize frame-to-frame drift of the robust log depth scale."""
    pred = pred_depth.squeeze(-1) if pred_depth.shape[-1] == 1 else pred_depth
    gt = gt_depth.squeeze(-1) if gt_depth.shape[-1] == 1 else gt_depth
    mask = valid_mask.bool() & torch.isfinite(pred) & torch.isfinite(gt)
    mask &= (pred > 1e-6) & (gt > 1e-6)
    if pred.shape != gt.shape or mask.shape != gt.shape:
        raise ValueError("pred_depth, gt_depth and valid_mask must share [B,S,H,W]")

    per_frame: List[torch.Tensor] = []
    for batch_idx in range(pred.shape[0]):
        sequence: List[torch.Tensor] = []
        for frame_idx in range(pred.shape[1]):
            current_mask = mask[batch_idx, frame_idx]
            if int(current_mask.sum()) < 32:
                continue
            log_ratio = torch.log(pred[batch_idx, frame_idx][current_mask]) - torch.log(
                gt[batch_idx, frame_idx][current_mask]
            )
            sequence.append(log_ratio.median())
        if len(sequence) >= 2:
            scales = torch.stack(sequence)
            per_frame.append(torch.mean(torch.abs(scales - scales.mean())))
    if not per_frame:
        return pred.sum() * 0.0
    return torch.stack(per_frame).mean()


def depth_global_scale_loss(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Penalize absolute robust log-scale error instead of only scale drift."""
    pred = pred_depth.squeeze(-1) if pred_depth.shape[-1] == 1 else pred_depth
    gt = gt_depth.squeeze(-1) if gt_depth.shape[-1] == 1 else gt_depth
    mask = valid_mask.bool() & torch.isfinite(pred) & torch.isfinite(gt)
    mask &= (pred > 1e-6) & (gt > 1e-6)
    if pred.shape != gt.shape or mask.shape != gt.shape:
        raise ValueError("pred_depth, gt_depth and valid_mask must share [B,S,H,W]")

    per_sequence: List[torch.Tensor] = []
    for batch_idx in range(pred.shape[0]):
        sequence: List[torch.Tensor] = []
        for frame_idx in range(pred.shape[1]):
            current_mask = mask[batch_idx, frame_idx]
            if int(current_mask.sum()) < 32:
                continue
            log_ratio = torch.log(pred[batch_idx, frame_idx][current_mask]) - torch.log(
                gt[batch_idx, frame_idx][current_mask]
            )
            sequence.append(log_ratio.median())
        if sequence:
            per_sequence.append(torch.stack(sequence).mean().abs())
    if not per_sequence:
        return pred.sum() * 0.0
    return torch.stack(per_sequence).mean()


@torch.no_grad()
def depth_scale_metrics(
    pred_depth: torch.Tensor,
    gt_depth: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Dict[str, float]:
    """Measure both absolute depth scale error and frame-to-frame drift."""
    pred = pred_depth.squeeze(-1) if pred_depth.shape[-1] == 1 else pred_depth
    gt = gt_depth.squeeze(-1) if gt_depth.shape[-1] == 1 else gt_depth
    mask = valid_mask.bool() & torch.isfinite(pred) & torch.isfinite(gt)
    mask &= (pred > 1e-6) & (gt > 1e-6)
    if pred.shape != gt.shape or mask.shape != gt.shape:
        raise ValueError("pred_depth, gt_depth and valid_mask must share [B,S,H,W]")

    drifts: List[torch.Tensor] = []
    global_errors: List[torch.Tensor] = []
    scale_ratios: List[torch.Tensor] = []
    for batch_idx in range(pred.shape[0]):
        sequence: List[torch.Tensor] = []
        for frame_idx in range(pred.shape[1]):
            current_mask = mask[batch_idx, frame_idx]
            if int(current_mask.sum()) < 32:
                continue
            log_ratio = torch.log(pred[batch_idx, frame_idx][current_mask]) - torch.log(
                gt[batch_idx, frame_idx][current_mask]
            )
            sequence.append(log_ratio.median())
        if sequence:
            scales = torch.stack(sequence)
            mean_log_scale = scales.mean()
            global_errors.append(mean_log_scale.abs())
            scale_ratios.append(mean_log_scale.exp())
            if len(sequence) >= 2:
                drifts.append(torch.mean(torch.abs(scales - mean_log_scale)))

    zero = pred.new_zeros(())
    return {
        "depth_scale_consistency": float(
            (torch.stack(drifts).mean() if drifts else zero).cpu()
        ),
        "depth_global_log_scale_error": float(
            (torch.stack(global_errors).mean() if global_errors else zero).cpu()
        ),
        "depth_global_scale_ratio": float(
            (torch.stack(scale_ratios).mean() if scale_ratios else zero).cpu()
        ),
    }


def _umeyama_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    src_centered = source - source_mean
    tgt_centered = target - target_mean
    covariance = tgt_centered.T @ src_centered / max(len(source), 1)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt
    variance = np.mean(np.sum(src_centered**2, axis=1))
    scale = float(np.sum(singular_values * np.diag(correction)) / max(variance, 1e-12))
    translation = target_mean - scale * (rotation @ source_mean)
    return (scale * (rotation @ source.T)).T + translation


@torch.no_grad()
def trajectory_consistency_metrics(
    pred_pose_encoding: torch.Tensor,
    gt_poses_c2w: torch.Tensor,
) -> Dict[str, float]:
    pred = pose_encoding_to_c2w(pred_pose_encoding.float())
    gt = _as_homogeneous(gt_poses_c2w.float())
    pred_step, pred_relative_rotation = _local_steps(pred)
    gt_step, gt_relative_rotation = _local_steps(gt)

    pred_lengths = pred_step.norm(dim=-1)
    gt_lengths = gt_step.norm(dim=-1)
    trajectory_scale_ratio = pred_lengths.sum(dim=1) / gt_lengths.sum(dim=1).clamp_min(1e-6)
    global_log_scale_error = trajectory_scale_ratio.clamp_min(1e-6).log().abs().mean()
    scale = (gt_lengths.sum(dim=1) / pred_lengths.sum(dim=1).clamp_min(1e-6))[:, None, None]
    translation_rpe = torch.linalg.norm(pred_step * scale - gt_step, dim=-1).mean()
    rotation_error = torch.matmul(
        pred_relative_rotation.transpose(-1, -2), gt_relative_rotation
    )
    rotation_rpe_deg = _rotation_geodesic(rotation_error).mean() * 180.0 / math.pi
    log_step_ratio = torch.log(pred_lengths.clamp_min(1e-6)) - torch.log(
        gt_lengths.clamp_min(1e-6)
    )
    scale_drift = log_step_ratio.std(dim=1, unbiased=False).mean()

    ate_values = []
    for batch_idx in range(pred.shape[0]):
        pred_centers = pred[batch_idx, :, :3, 3].cpu().numpy()
        gt_centers = gt[batch_idx, :, :3, 3].cpu().numpy()
        aligned = _umeyama_align(pred_centers, gt_centers)
        ate_values.append(float(np.sqrt(np.mean(np.sum((aligned - gt_centers) ** 2, axis=1)))))
    return {
        "trajectory_ate_sim3": float(np.mean(ate_values)),
        "trajectory_rpe_translation": float(translation_rpe.cpu()),
        "trajectory_rpe_rotation_deg": float(rotation_rpe_deg.cpu()),
        "trajectory_log_scale_drift": float(scale_drift.cpu()),
        "trajectory_global_log_scale_error": float(global_log_scale_error.cpu()),
        "trajectory_global_scale_ratio": float(trajectory_scale_ratio.mean().cpu()),
    }


@torch.no_grad()
def geometry_trajectory_consistency_metrics(
    geometry_poses_c2w: torch.Tensor,
    gt_poses_c2w: torch.Tensor,
) -> Dict[str, float]:
    """Score the camera trajectory actually used to assemble the point cloud.

    Both trajectories are moved into their own first-camera gauge before
    comparison. This removes only the arbitrary global SE(3) frame while
    preserving metric scale, relative translation, rotation, and drift. The
    legacy ``trajectory_consistency_metrics`` is intentionally left unchanged
    for historical reports about the Stream3R camera head.
    """
    pred = _as_homogeneous(geometry_poses_c2w.float())
    gt = _as_homogeneous(gt_poses_c2w.float())
    if pred.shape != gt.shape:
        raise ValueError("geometry and ground-truth poses must share shape")
    pred = torch.linalg.inv(pred[:, :1]) @ pred
    gt = torch.linalg.inv(gt[:, :1]) @ gt
    pred_step, pred_relative_rotation = _local_steps(pred)
    gt_step, gt_relative_rotation = _local_steps(gt)

    pred_lengths = pred_step.norm(dim=-1)
    gt_lengths = gt_step.norm(dim=-1)
    trajectory_scale_ratio = pred_lengths.sum(dim=1) / gt_lengths.sum(dim=1).clamp_min(1e-6)
    global_log_scale_error = trajectory_scale_ratio.clamp_min(1e-6).log().abs().mean()
    scale = (gt_lengths.sum(dim=1) / pred_lengths.sum(dim=1).clamp_min(1e-6))[:, None, None]
    translation_rpe = torch.linalg.norm(pred_step * scale - gt_step, dim=-1).mean()
    rotation_error = torch.matmul(
        pred_relative_rotation.transpose(-1, -2), gt_relative_rotation
    )
    rotation_rpe_deg = _rotation_geodesic(rotation_error).mean() * 180.0 / math.pi
    log_step_ratio = torch.log(pred_lengths.clamp_min(1e-6)) - torch.log(
        gt_lengths.clamp_min(1e-6)
    )
    scale_drift = log_step_ratio.std(dim=1, unbiased=False).mean()

    ate_values = []
    for batch_idx in range(pred.shape[0]):
        pred_centers = pred[batch_idx, :, :3, 3].cpu().numpy()
        gt_centers = gt[batch_idx, :, :3, 3].cpu().numpy()
        aligned = _umeyama_align(pred_centers, gt_centers)
        ate_values.append(
            float(np.sqrt(np.mean(np.sum((aligned - gt_centers) ** 2, axis=1))))
        )
    return {
        "geometry_trajectory_ate_sim3": float(np.mean(ate_values)),
        "geometry_trajectory_rpe_translation": float(translation_rpe.cpu()),
        "geometry_trajectory_rpe_rotation_deg": float(rotation_rpe_deg.cpu()),
        "geometry_trajectory_log_scale_drift": float(scale_drift.cpu()),
        "geometry_trajectory_global_log_scale_error": float(global_log_scale_error.cpu()),
        "geometry_trajectory_global_scale_ratio": float(
            trajectory_scale_ratio.mean().cpu()
        ),
    }


@torch.no_grad()
def relative_pose_residual_records(
    pred_pose_encoding: torch.Tensor,
    gt_poses_c2w: torch.Tensor,
) -> List[Dict[str, object]]:
    """Return empirical relative-odometry residuals after one scale alignment."""
    pred = pose_encoding_to_c2w(pred_pose_encoding.float())
    gt = _as_homogeneous(gt_poses_c2w.float())
    pred_step, _ = _local_steps(pred)
    gt_step, _ = _local_steps(gt)
    scale = (gt_step.norm(dim=-1).sum(dim=1) / pred_step.norm(dim=-1).sum(dim=1).clamp_min(1e-6))

    records: List[Dict[str, object]] = []
    for batch_idx in range(pred.shape[0]):
        pred_scaled = pred[batch_idx].clone()
        first_center = pred_scaled[0, :3, 3].clone()
        pred_scaled[:, :3, 3] = first_center + scale[batch_idx] * (
            pred_scaled[:, :3, 3] - first_center
        )
        for frame_idx in range(1, pred.shape[1]):
            pred_rel = torch.linalg.inv(pred_scaled[frame_idx - 1]) @ pred_scaled[frame_idx]
            gt_rel = torch.linalg.inv(gt[batch_idx, frame_idx - 1]) @ gt[batch_idx, frame_idx]
            residual = torch.linalg.inv(gt_rel) @ pred_rel
            rotation = residual[:3, :3]
            angle = _rotation_geodesic(rotation[None])[0]
            axis_vector = torch.stack(
                [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
            )
            axis = axis_vector / (2.0 * torch.sin(angle).abs().clamp_min(1e-6))
            axis_angle_deg = axis * angle * 180.0 / math.pi
            records.append(
                {
                    "translation": [float(x) for x in residual[:3, 3].cpu()],
                    "rotation_axis_angle_deg": [float(x) for x in axis_angle_deg.cpu()],
                }
            )
    return records
