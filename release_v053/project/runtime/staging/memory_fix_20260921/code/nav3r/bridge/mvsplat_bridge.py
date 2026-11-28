from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from dacite import from_dict
from omegaconf import OmegaConf

from .geometry import scale_intrinsics
from .hints import build_depth_hints_from_sparse_points_batch
from .adaptive_depth import resolve_adaptive_depth_bounds


def _resolve_repo_root(repo_root: Optional[Path]) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    return Path(__file__).resolve().parents[2]


class MVSplatPriorBridge:
    """
    Thin adapter to run MVSplat encoder as a frozen sparse-prior generator.

    Notes:
    - This bridge only uses MVSplat encoder outputs (depth + gaussians).
    - It is intentionally isolated from Stream3R code paths and can be enabled lazily.
    """

    def __init__(
        self,
        checkpoint_path: str,
        encoder_cfg_path: str = "mvsplat/config/model/encoder/costvolume_re10k.yaml",
        repo_root: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.repo_root = _resolve_repo_root(repo_root)
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        mvsplat_root = self.repo_root / "mvsplat"
        if not mvsplat_root.exists():
            raise FileNotFoundError(f"MVSplat root not found: {mvsplat_root}")
        if str(mvsplat_root) not in sys.path:
            sys.path.insert(0, str(mvsplat_root))

        # Lazy import after path injection.
        from src.global_cfg import set_cfg
        # Import the inference encoder directly. ``src.model.encoder`` also
        # imports its WandB/color-map visualizer eagerly, which is unnecessary
        # for sparse-prior inference on a headless training node.
        from src.model.encoder.encoder_costvolume import (
            EncoderCostVolume,
            EncoderCostVolumeCfg,
        )

        # Encoder depends on global cfg for number of context views.
        set_cfg(
            OmegaConf.create(
                {
                    "mode": "test",
                    "dataset": {"view_sampler": {"num_context_views": 2}},
                }
            )
        )

        cfg_file = self.repo_root / encoder_cfg_path
        if not cfg_file.exists():
            raise FileNotFoundError(f"MVSplat encoder config not found: {cfg_file}")
        cfg_dict = OmegaConf.to_container(OmegaConf.load(cfg_file), resolve=True)
        encoder_cfg = from_dict(EncoderCostVolumeCfg, cfg_dict)

        self.encoder = EncoderCostVolume(encoder_cfg)
        self.encoder.to(self.device)
        self.encoder.eval()

        checkpoint_file = self.repo_root / checkpoint_path
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"MVSplat checkpoint not found: {checkpoint_file}")
        self._load_encoder_weights(checkpoint_file)

    def _load_encoder_weights(self, checkpoint_file: Path) -> None:
        ckpt = torch.load(checkpoint_file, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unexpected checkpoint format for {checkpoint_file}")

        # MVSplat training checkpoints usually prefix keys with "encoder.".
        if any(k.startswith("encoder.") for k in state_dict.keys()):
            state_dict = {
                k.replace("encoder.", "", 1): v
                for k, v in state_dict.items()
                if k.startswith("encoder.")
            }

        model_state = self.encoder.state_dict()
        filtered_state: Dict[str, torch.Tensor] = {}
        unexpected_keys: List[str] = []
        shape_mismatches: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []

        for key, value in state_dict.items():
            if key not in model_state:
                unexpected_keys.append(key)
                continue
            if model_state[key].shape != value.shape:
                shape_mismatches.append(
                    (key, tuple(value.shape), tuple(model_state[key].shape))
                )
                continue
            filtered_state[key] = value

        if len(filtered_state) == 0:
            raise RuntimeError(
                f"[Nav3R][MVSplat] No compatible encoder weights found in {checkpoint_file}. "
                "Please check nav3r_mvsplat_encoder_cfg / nav3r_mvsplat_ckpt pairing."
            )

        missing, unexpected = self.encoder.load_state_dict(filtered_state, strict=False)
        load_ratio = len(filtered_state) / max(len(model_state), 1)
        print(
            "[Nav3R][MVSplat] Encoder weight load summary: "
            f"loaded={len(filtered_state)}/{len(model_state)} ({load_ratio:.2%}), "
            f"missing={len(missing)}, unexpected={len(unexpected_keys) + len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatches)}"
        )
        if shape_mismatches:
            preview = ", ".join(
                f"{k}: ckpt{s_ckpt} vs model{s_model}"
                for k, s_ckpt, s_model in shape_mismatches[:5]
            )
            print(f"[Nav3R][MVSplat] First shape mismatches: {preview}")
        if load_ratio < 0.6:
            print(
                "[Nav3R][MVSplat] WARNING: low encoder weight overlap. "
                "MVSplat prior quality may be poor; verify ckpt and encoder config match."
            )

    @staticmethod
    def _project_rotation_to_so3(rotation: torch.Tensor) -> torch.Tensor:
        """
        Project an arbitrary 3x3 matrix to the closest valid rotation matrix.
        This prevents downstream e3nn SH-rotation assertions on det(R) == 1.
        """
        original_dtype = rotation.dtype
        rot = rotation.to(dtype=torch.float64)

        u, _, vh = torch.linalg.svd(rot)
        r = u @ vh

        det = torch.linalg.det(r)
        fix = torch.ones((*det.shape, 3), device=det.device, dtype=rot.dtype)
        fix[..., 2] = torch.where(
            det < 0,
            -torch.ones_like(det, dtype=rot.dtype),
            torch.ones_like(det, dtype=rot.dtype),
        )
        r = u @ torch.diag_embed(fix) @ vh

        finite_mask = torch.isfinite(r).all(dim=-1).all(dim=-1)
        if not finite_mask.all():
            eye = torch.eye(3, dtype=rot.dtype, device=rot.device)
            eye = eye.expand_as(r)
            r = torch.where(finite_mask[..., None, None], r, eye)

        return r.to(dtype=original_dtype)

    @classmethod
    def _sanitize_pose_c2w(cls, pose_c2w: torch.Tensor) -> torch.Tensor:
        if pose_c2w.shape[-2:] != (4, 4):
            raise ValueError(f"pose_c2w must be [..., 4, 4], got {tuple(pose_c2w.shape)}")
        original_dtype = pose_c2w.dtype
        pose = pose_c2w.clone().to(dtype=torch.float64)

        finite_mask = torch.isfinite(pose).all(dim=-1).all(dim=-1)
        if not finite_mask.all():
            eye = torch.eye(4, dtype=pose.dtype, device=pose.device)
            eye = eye.expand_as(pose)
            pose = torch.where(finite_mask[..., None, None], pose, eye)

        pose[..., :3, :3] = cls._project_rotation_to_so3(pose[..., :3, :3]).to(
            dtype=pose.dtype
        )
        pose[..., 3, :] = 0
        pose[..., 3, 3] = 1
        return pose.to(dtype=original_dtype)

    @staticmethod
    def _pixel_to_normalized_intrinsics(
        intrinsics: torch.Tensor, image_hw: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Convert pixel-space K to MVSplat's normalized-K convention.
        """
        h, w = image_hw
        out = intrinsics.clone()
        out[..., 0, :] /= float(w)
        out[..., 1, :] /= float(h)
        return out

    @torch.no_grad()
    def infer_sparse_prior(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        pose0_c2w: torch.Tensor,
        pose1_c2w: torch.Tensor,
        k0_pixel: torch.Tensor,
        k1_pixel: torch.Tensor,
        mvs_image_hw: Tuple[int, int] = (256, 256),
        near: float = 0.5,
        far: float = 20.0,
        adaptive_depth: bool = False,
        reference_baseline: float = 1.0,
        depth_scale_min: float = 0.5,
        depth_scale_max: float = 2.0,
        depth_adaptation_lower_ratio: float = 0.0,
        depth_adaptation_upper_ratio: float = float("inf"),
        min_opacity: float = 0.2,
        max_points: Optional[int] = 120_000,
    ) -> Dict[str, torch.Tensor]:
        """
        Run two-view MVSplat encoder and return sparse world points + confidence.

        Args:
            image0/image1: [3, H, W], range [0, 1].
            pose*_c2w: [4, 4], camera-to-world.
            k*_pixel: [3, 3], pixel-space intrinsics aligned with raw image sizes.
        """
        if image0.ndim != 3 or image1.ndim != 3:
            raise ValueError("image0/image1 must have shape [3, H, W]")
        # MVSplat uses matrix inverse internally; force fp32 to avoid bf16 inverse failures.
        image0 = image0.to(dtype=torch.float32)
        image1 = image1.to(dtype=torch.float32)
        pose0_c2w = self._sanitize_pose_c2w(pose0_c2w.to(dtype=torch.float32))
        pose1_c2w = self._sanitize_pose_c2w(pose1_c2w.to(dtype=torch.float32))
        k0_pixel = k0_pixel.to(dtype=torch.float32)
        k1_pixel = k1_pixel.to(dtype=torch.float32)
        used_near, used_far, anchor_baseline, depth_scale = resolve_adaptive_depth_bounds(
            pose0_c2w,
            pose1_c2w,
            near=near,
            far=far,
            enabled=adaptive_depth,
            reference_baseline=reference_baseline,
            min_scale=depth_scale_min,
            max_scale=depth_scale_max,
            lower_ratio=depth_adaptation_lower_ratio,
            upper_ratio=depth_adaptation_upper_ratio,
        )

        raw_h, raw_w = image0.shape[-2:]
        target_h, target_w = mvs_image_hw

        image0_rs = F.interpolate(
            image0.unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        image1_rs = F.interpolate(
            image1.unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        k0_rs = scale_intrinsics(k0_pixel, (raw_h, raw_w), (target_h, target_w))
        k1_rs = scale_intrinsics(k1_pixel, (raw_h, raw_w), (target_h, target_w))
        k0_norm = self._pixel_to_normalized_intrinsics(k0_rs, (target_h, target_w))
        k1_norm = self._pixel_to_normalized_intrinsics(k1_rs, (target_h, target_w))

        context = {
            "image": torch.stack([image0_rs, image1_rs], dim=0)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32),
            "extrinsics": torch.stack([pose0_c2w, pose1_c2w], dim=0)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32),
            "intrinsics": torch.stack([k0_norm, k1_norm], dim=0)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32),
            "near": torch.full((1, 2), used_near, device=self.device, dtype=torch.float32),
            "far": torch.full((1, 2), used_far, device=self.device, dtype=torch.float32),
        }

        rot_det = torch.linalg.det(context["extrinsics"][..., :3, :3])
        if not torch.isfinite(rot_det).all():
            raise RuntimeError("[Nav3R][MVSplat] Invalid extrinsics: non-finite rotation determinant.")
        if not torch.allclose(
            rot_det,
            torch.ones_like(rot_det),
            rtol=1e-3,
            atol=1e-4,
        ):
            context["extrinsics"][..., :3, :3] = self._project_rotation_to_so3(
                context["extrinsics"][..., :3, :3]
            ).to(dtype=context["extrinsics"].dtype)

        visualization_dump: Dict[str, torch.Tensor] = {}
        autocast_ctx = (
            torch.autocast(device_type=self.device.type, enabled=False)
            if self.device.type in {"cuda", "cpu"}
            else nullcontext()
        )
        with autocast_ctx:
            gaussians = self.encoder(
                context=context,
                global_step=0,
                deterministic=True,
                visualization_dump=visualization_dump,
                scene_names=None,
            )

        points_world = gaussians.means[0]
        opacities = gaussians.opacities[0]
        if min_opacity is not None:
            keep_mask = opacities > float(min_opacity)
            points_world = points_world[keep_mask]
            opacities = opacities[keep_mask]

        if max_points is not None and points_world.shape[0] > max_points:
            keep_idx = torch.linspace(
                0,
                points_world.shape[0] - 1,
                steps=max_points,
                device=points_world.device,
            ).long()
            points_world = points_world[keep_idx]
            opacities = opacities[keep_idx]

        depth = visualization_dump.get("depth")
        if depth is not None:
            # [B, V, H, W, srf, spp] -> [V, H, W]
            depth = depth[0, :, :, :, 0, 0]

        return {
            "points_world": points_world,
            "point_weights": opacities,
            "depth_anchors": depth,
            "k_resized_pixel": torch.stack([k0_rs, k1_rs], dim=0),
            "image_hw": torch.tensor([target_h, target_w], device=self.device),
            "used_near": torch.tensor(used_near, device=self.device),
            "used_far": torch.tensor(used_far, device=self.device),
            "anchor_baseline": torch.tensor(anchor_baseline, device=self.device),
            "depth_scale": torch.tensor(depth_scale, device=self.device),
        }

    @torch.no_grad()
    def project_prior_to_hints(
        self,
        points_world: torch.Tensor,
        point_weights: Optional[torch.Tensor],
        poses_c2w: torch.Tensor,
        intrinsics_pixel: torch.Tensor,
        image_hw: Tuple[int, int],
        min_weight: Optional[float] = 0.2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Project sparse prior to all sequence frames as depth hints.

        Returns:
            hints: [S, 1, H, W]
            masks: [S, 1, H, W]
        """
        hints, masks = build_depth_hints_from_sparse_points_batch(
            sparse_points_per_batch=[points_world],
            poses_c2w=poses_c2w.unsqueeze(0),
            intrinsics=intrinsics_pixel.unsqueeze(0),
            image_hw=image_hw,
            point_weights_per_batch=[point_weights] if point_weights is not None else None,
            min_weight=min_weight,
        )
        return hints[0], masks[0]
