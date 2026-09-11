from __future__ import annotations

import json
from pathlib import Path
from collections import OrderedDict
from typing import Literal, Optional, Tuple, Union

import torch

from .pose_noise import _skew_symmetric
from .pose_uncertainty import cumulative_pose_uncertainty


def load_pose_residual_bank(
    path: str,
    *,
    sampling_mode: Literal["iid", "trajectory"] = "iid",
) -> torch.Tensor:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = payload.get("residuals", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        raise ValueError(f"Pose residual bank is empty or invalid: {path}")
    if sampling_mode not in {"iid", "trajectory"}:
        raise ValueError(f"Unsupported pose residual sampling mode: {sampling_mode}")
    values: list[list[float]] = []
    trajectory_values: OrderedDict[str, list[list[float]]] = OrderedDict()
    for record in records:
        translation = record.get("translation")
        rotation = record.get("rotation_axis_angle_deg")
        if not isinstance(translation, list) or len(translation) != 3:
            raise ValueError("Each pose residual needs a 3-vector translation")
        if not isinstance(rotation, list) or len(rotation) != 3:
            raise ValueError("Each pose residual needs a 3-vector rotation_axis_angle_deg")
        residual = [*translation, *rotation]
        values.append(residual)
        if sampling_mode == "trajectory":
            scene_id = record.get("scene_id")
            if not isinstance(scene_id, str) or not scene_id:
                raise ValueError(
                    "Trajectory pose residual sampling requires a scene_id on every record"
                )
            trajectory_values.setdefault(scene_id, []).append(residual)
    if sampling_mode == "trajectory":
        lengths = {len(item) for item in trajectory_values.values()}
        if len(lengths) != 1:
            raise ValueError(
                "Trajectory pose residual sampling requires equal-length scene sequences"
            )
        bank = torch.tensor(list(trajectory_values.values()), dtype=torch.float32)
    else:
        bank = torch.tensor(values, dtype=torch.float32)
    if not torch.isfinite(bank).all():
        raise ValueError("Pose residual bank contains non-finite values")
    return bank


def perturb_camera_poses_empirical(
    poses_c2w: torch.Tensor,
    residual_bank: torch.Tensor,
    *,
    probability: float = 1.0,
    residual_scale: float = 1.0,
    keep_first: bool = True,
    generator: Optional[torch.Generator] = None,
    return_uncertainty: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Apply sampled real estimator residuals cumulatively as odometry drift."""
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected poses [B,S,4,4], got {tuple(poses_c2w.shape)}")
    if (
        residual_bank.ndim not in {2, 3}
        or residual_bank.shape[-1] != 6
        or residual_bank.shape[0] == 0
    ):
        raise ValueError(
            "residual_bank must be non-empty [N,6] IID residuals or "
            "[T,L,6] trajectory residuals"
        )
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0,1]")
    if residual_scale < 0:
        raise ValueError("residual_scale must be non-negative")
    if poses_c2w.shape[1] < 2 or residual_scale == 0 or probability == 0:
        output = poses_c2w.clone()
        if not return_uncertainty:
            return output
        uncertainty = torch.zeros(
            poses_c2w.shape[0],
            poses_c2w.shape[1],
            2,
            device=poses_c2w.device,
            dtype=poses_c2w.dtype,
        )
        return output, uncertainty

    compute_dtype = poses_c2w.dtype if poses_c2w.dtype in (torch.float32, torch.float64) else torch.float32
    poses = poses_c2w.to(dtype=compute_dtype)
    bank = residual_bank.to(device=poses.device, dtype=compute_dtype)
    bsz, seq_len = poses.shape[:2]
    if bank.ndim == 2:
        indices = torch.randint(
            bank.shape[0], (bsz, seq_len - 1), device=poses.device, generator=generator
        )
        sampled = bank[indices]
    else:
        if bank.shape[1] < seq_len - 1:
            raise ValueError(
                "Trajectory residuals are shorter than the requested camera sequence"
            )
        trajectory_indices = torch.randint(
            bank.shape[0], (bsz,), device=poses.device, generator=generator
        )
        max_start = bank.shape[1] - (seq_len - 1)
        if max_start:
            starts = torch.randint(
                max_start + 1, (bsz,), device=poses.device, generator=generator
            )
            offsets = torch.arange(seq_len - 1, device=poses.device)
            sampled = bank[trajectory_indices[:, None], starts[:, None] + offsets[None, :]]
        else:
            sampled = bank[trajectory_indices]
    sampled = sampled * float(residual_scale)
    active = (
        torch.rand((bsz, 1), device=poses.device, generator=generator) < probability
    ).to(compute_dtype)
    sampled = sampled * active[..., None]
    uncertainty = cumulative_pose_uncertainty(sampled)

    delta = torch.eye(4, device=poses.device, dtype=compute_dtype).expand(
        bsz, seq_len - 1, 4, 4
    ).clone()
    delta[..., :3, :3] = torch.matrix_exp(
        _skew_symmetric(sampled[..., 3:] * torch.pi / 180.0)
    )
    delta[..., :3, 3] = sampled[..., :3]

    output = poses.clone()
    if not keep_first:
        output[:, 0] = poses[:, 0] @ delta[:, 0]
    for frame_idx in range(1, seq_len):
        clean_relative = torch.linalg.inv(poses[:, frame_idx - 1]) @ poses[:, frame_idx]
        noisy_relative = clean_relative @ delta[:, frame_idx - 1]
        output[:, frame_idx] = output[:, frame_idx - 1] @ noisy_relative
    output[..., 3, :] = 0
    output[..., 3, 3] = 1
    output = output.to(dtype=poses_c2w.dtype)
    if return_uncertainty:
        return output, uncertainty.to(dtype=poses_c2w.dtype)
    return output
