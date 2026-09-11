from __future__ import annotations

from typing import Optional, Tuple, Union

import torch


def _skew_symmetric(vectors: torch.Tensor) -> torch.Tensor:
    x, y, z = vectors.unbind(dim=-1)
    zeros = torch.zeros_like(x)
    return torch.stack(
        (zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=-1
    ).reshape(*vectors.shape[:-1], 3, 3)


def perturb_camera_poses(
    poses_c2w: torch.Tensor,
    *,
    translation_std: float,
    rotation_std_deg: float,
    probability: float = 1.0,
    keep_first: bool = True,
    generator: Optional[torch.Generator] = None,
    return_uncertainty: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Apply zero-mean local-frame SE(3) noise without mutating input poses.

    One Bernoulli decision is made per sequence. The first pose can be kept as
    the reference frame, which models relative odometry drift rather than an
    irrelevant global coordinate transform.
    """
    if poses_c2w.ndim != 4 or poses_c2w.shape[-2:] != (4, 4):
        raise ValueError(f"Expected poses [B,S,4,4], got {tuple(poses_c2w.shape)}")
    if translation_std < 0 or rotation_std_deg < 0:
        raise ValueError("Pose-noise standard deviations must be non-negative")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Pose-noise probability must be in [0,1]")
    if translation_std == 0 and rotation_std_deg == 0:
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

    bsz, seq_len = poses_c2w.shape[:2]
    device = poses_c2w.device
    compute_dtype = (
        poses_c2w.dtype
        if poses_c2w.dtype in (torch.float32, torch.float64)
        else torch.float32
    )
    poses = poses_c2w.to(dtype=compute_dtype)

    active = torch.rand(
        (bsz, 1, 1), device=device, dtype=compute_dtype, generator=generator
    ) < probability
    translation = torch.randn(
        (bsz, seq_len, 3),
        device=device,
        dtype=compute_dtype,
        generator=generator,
    ) * float(translation_std)
    rotation_std_rad = float(rotation_std_deg) * torch.pi / 180.0
    rotation_vectors = torch.randn(
        (bsz, seq_len, 3),
        device=device,
        dtype=compute_dtype,
        generator=generator,
    ) * rotation_std_rad

    view_mask = active.expand(bsz, seq_len, 1)
    if keep_first and seq_len > 0:
        view_mask = view_mask.clone()
        view_mask[:, 0] = False
    translation = translation * view_mask
    rotation_vectors = rotation_vectors * view_mask
    uncertainty = torch.stack(
        [
            torch.linalg.vector_norm(translation, dim=-1),
            torch.linalg.vector_norm(rotation_vectors, dim=-1)
            * (180.0 / torch.pi),
        ],
        dim=-1,
    )

    # matrix_exp maps a skew-symmetric axis-angle matrix to SO(3).
    delta_rotation = torch.matrix_exp(_skew_symmetric(rotation_vectors))
    delta = torch.eye(4, device=device, dtype=compute_dtype).expand(
        bsz, seq_len, 4, 4
    ).clone()
    delta[..., :3, :3] = delta_rotation
    delta[..., :3, 3] = translation

    perturbed = poses @ delta
    perturbed[..., 3, :] = 0
    perturbed[..., 3, 3] = 1
    perturbed = perturbed.to(dtype=poses_c2w.dtype)
    if return_uncertainty:
        return perturbed, uncertainty.to(dtype=poses_c2w.dtype)
    return perturbed
