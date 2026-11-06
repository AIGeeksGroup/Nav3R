from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np


class ZPlusMGeometryProvider:
    """Rolling-window zplusm geometry inference for a single 48GB GPU.

    The provider keeps zplusm and MVSplat cached. It skips MVSplat for the first
    observation, where no stereo pair exists, and uses zplusm's monocular first
    pass. This avoids a fail-closed first action while preserving the same
    learned reconstruction model.
    """

    def __init__(
        self,
        *,
        weights_path: Path,
        mvsplat_checkpoint: Path,
        mvsplat_encoder_config: Path,
        device: str = "cuda:0",
        image_width: int = 518,
        image_height: int = 392,
        mvsplat_width: int = 256,
        mvsplat_height: int = 256,
        max_pairs: int = 6,
        min_opacity: float = 0.2,
        max_points: int = 120_000,
        outlier_quantile: float = 0.99,
        stream_mode: str = "window",
        sensor_hfov_deg: float = 42.0,
        bootstrap_min_baseline_m: float = 0.05,
    ) -> None:
        import torch
        from stream3r.models.components.utils.pose_enc import (
            pose_encoding_to_extri_intri,
        )

        from nav3r.stream_session import StreamSession
        from nav3r.visualization.utils import (
            build_pairs,
            compose_depth_hint_channels,
            get_mvsplat_bridge,
            get_stream3r_model,
            merge_sparse_points,
            predictions_to_export_dict,
            sparse_points_to_hints,
        )

        self.torch = torch
        self.pose_encoding_to_extri_intri = pose_encoding_to_extri_intri
        self.StreamSession = StreamSession
        self.build_pairs = build_pairs
        self.compose_depth_hint_channels = compose_depth_hint_channels
        self.get_mvsplat_bridge = get_mvsplat_bridge
        self.get_stream3r_model = get_stream3r_model
        self.merge_sparse_points = merge_sparse_points
        self.predictions_to_export_dict = predictions_to_export_dict
        self.sparse_points_to_hints = sparse_points_to_hints

        self.device = torch.device(device)
        self.weights_path = str(Path(weights_path).resolve())
        self.mvsplat_checkpoint = str(Path(mvsplat_checkpoint).resolve())
        self.mvsplat_encoder_config = str(
            Path(mvsplat_encoder_config).resolve()
        )
        import os as _os
        self.recon_fix = str(_os.environ.get("NAV3R_RECON_FIX", "none")).strip().lower()
        if self.recon_fix not in {"none", "intrinsics", "aspect"}:
            raise ValueError(f"NAV3R_RECON_FIX must be none|intrinsics|aspect, got {self.recon_fix}")
        if self.recon_fix == "aspect":
            # portrait sensor (W<H): keep the sensor aspect; sizes must be multiples of 14 for the ViT patching
            sw, sh = int(_os.environ.get("NAV3R_RECON_FIX_SENSOR_W", "360")), int(_os.environ.get("NAV3R_RECON_FIX_SENSOR_H", "640"))
            long_side = 518
            if sh >= sw:
                image_height = long_side; image_width = max(14, int(round(sw / sh * long_side / 14.0)) * 14)
            else:
                image_width = long_side; image_height = max(14, int(round(sh / sw * long_side / 14.0)) * 14)
        self.sensor_image_wh = None  # set on the first frame (actual sensor resolution)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.mvsplat_width = int(mvsplat_width)
        self.mvsplat_height = int(mvsplat_height)
        self.max_pairs = int(max_pairs)
        self.min_opacity = float(min_opacity)
        self.max_points = int(max_points)
        self.outlier_quantile = float(outlier_quantile)
        if stream_mode not in {"causal", "window"}:
            raise ValueError("stream_mode must be 'causal' or 'window'")
        if not 0.0 < sensor_hfov_deg < 180.0:
            raise ValueError("sensor_hfov_deg must be in (0, 180)")
        if bootstrap_min_baseline_m < 0:
            raise ValueError("bootstrap_min_baseline_m must be non-negative")
        self.stream_mode = str(stream_mode)
        self.sensor_hfov_deg = float(sensor_hfov_deg)
        self.bootstrap_min_baseline_m = float(bootstrap_min_baseline_m)

        self.model, self.load_message, self.load_prefix = get_stream3r_model(
            weights_path=self.weights_path,
            in_chans=6,
            device=self.device,
            strict=False,
            local_hint_fusion=True,
            local_hint_hidden_dim=64,
            pose_uncertainty_fusion=False,
            pose_uncertainty_mass_preserving=False,
        )
        self.bridge = None
        self.session = None
        self.stream_frames_processed = 0
        self.bootstrap_views = 0

    def reset(self) -> None:
        if self.session is not None:
            self.session.clear()
        self.session = None
        self.stream_frames_processed = 0
        self.bootstrap_views = 0

    def snapshot_stream_state(self) -> Dict[str, Any]:
        """Snapshot the last quality-accepted streaming state transactionally."""

        return {
            "session_existed": self.session is not None,
            "session_state": (
                self.session.snapshot_state() if self.session is not None else None
            ),
            "stream_frames_processed": int(self.stream_frames_processed),
            "bootstrap_views": int(self.bootstrap_views),
        }

    def restore_stream_state(self, snapshot: Dict[str, Any]) -> None:
        if not bool(snapshot.get("session_existed")):
            if self.session is not None:
                self.session.clear()
            self.session = None
        else:
            if self.session is None:
                self.session = self.StreamSession(self.model, mode=self.stream_mode)
            self.session.restore_state(snapshot["session_state"])
        self.stream_frames_processed = int(snapshot["stream_frames_processed"])
        self.bootstrap_views = int(snapshot["bootstrap_views"])

    def _images_to_tensor(self, images_rgb: np.ndarray):
        images = np.asarray(images_rgb, dtype=np.uint8)
        self.sensor_image_wh = (int(images.shape[2]), int(images.shape[1]))
        tensors = []
        for frame in images:
            resized = cv2.resize(
                frame,
                (self.image_width, self.image_height),
                interpolation=cv2.INTER_LINEAR,
            )
            tensor = (
                self.torch.from_numpy(np.ascontiguousarray(resized))
                .permute(2, 0, 1)
                .float()
                / 255.0
            )
            tensors.append(tensor)
        return self.torch.stack(tensors, dim=0).to(self.device)

    def _sensor_depth_hints(
        self,
        sensor_depths_m: np.ndarray | None,
        *,
        image_hw: tuple[int, int],
        dtype,
    ):
        """Encode permitted Habitat depth observations as Nav3R hint channels."""
        if sensor_depths_m is None:
            return None, 0.0
        depths = np.asarray(sensor_depths_m, dtype=np.float32)
        if depths.ndim == 4 and depths.shape[-1] == 1:
            depths = depths[..., 0]
        if depths.ndim != 3 or len(depths) == 0:
            raise ValueError(
                "sensor_depths_m must have shape [S,H,W] or [S,H,W,1], got "
                f"{depths.shape}"
            )
        height, width = image_hw
        resized = np.stack(
            [
                cv2.resize(
                    depth,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                for depth in depths
            ]
        )
        valid = np.isfinite(resized) & (resized > 0.05) & (resized < 5.0)
        clean = np.where(valid, resized, 0.0).astype(np.float32)
        torch = self.torch
        depth_tensor = torch.from_numpy(clean).to(
            device=self.device, dtype=torch.float32
        )[None, :, None]
        mask_tensor = torch.from_numpy(valid.astype(np.float32)).to(
            device=self.device
        )[None, :, None]
        # Habitat depth is noiseless in this benchmark.  Confidence is one on
        # valid pixels and zero elsewhere, matching mask_confidence training.
        confidence_tensor = mask_tensor.clone()
        hints = self.compose_depth_hint_channels(
            depth_hints=depth_tensor,
            depth_masks=mask_tensor,
            depth_confidence=confidence_tensor,
            in_chans=6,
            hint_confidence_mode="mask_confidence",
        )
        if hints is None:
            return None, 0.0
        return hints.to(device=self.device, dtype=dtype), float(valid.mean())

    def _forward_persistent(self, images, depth_hints=None):
        session_reused = self.session is not None
        if self.session is None:
            self.session = self.StreamSession(self.model, mode=self.stream_mode)
        predictions = None
        batched = images.unsqueeze(0)
        for index in range(images.shape[0]):
            image_i = batched[:, index : index + 1]
            hint_i = (
                None
                if depth_hints is None
                else depth_hints[:, index : index + 1]
            )
            if hint_i is None:
                predictions = self.session.forward_stream(image_i)
            else:
                predictions = self.session.forward_stream(
                    image_i,
                    depth_hints=hint_i,
                )
        if predictions is None:
            raise RuntimeError("zplusm returned no predictions")
        self.stream_frames_processed += int(images.shape[0])
        predictions = self.session.get_last_prediction()
        self.session.retain_last_prediction()
        return predictions, session_reused

    def _opencv_poses_and_intrinsics(
        self, sensor_poses_c2w: np.ndarray, *, image_hw: tuple[int, int]
    ):
        poses = np.asarray(sensor_poses_c2w, dtype=np.float32)
        if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
            raise ValueError(
                "sensor_poses_c2w must have shape [S,4,4], got "
                f"{poses.shape}"
            )
        # Habitat sensor poses use OpenGL camera axes.  MVSplat and the sparse
        # depth rasterizer use OpenCV camera axes; the world frame is unchanged.
        gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        poses_cv = poses @ gl_to_cv[None]
        height, width = image_hw
        focal = 0.5 * float(width) / math.tan(
            math.radians(self.sensor_hfov_deg) * 0.5
        )
        focal_x, focal_y = focal, focal
        if self.recon_fix != "none" and self.sensor_image_wh is not None:
            focal_x, focal_y = self._known_focals(width, height)
        intrinsic = np.asarray(
            [
                [focal_x, 0.0, (float(width) - 1.0) * 0.5],
                [0.0, focal_y, (float(height) - 1.0) * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        torch = self.torch
        poses_tensor = torch.from_numpy(poses_cv).to(
            device=self.device, dtype=torch.float32
        )
        intrinsics = torch.from_numpy(intrinsic).to(
            device=self.device, dtype=torch.float32
        )
        intrinsics = intrinsics.unsqueeze(0).repeat(len(poses), 1, 1)
        return poses_tensor, intrinsics

    def _bootstrap_hints(self, images, sensor_poses_c2w):
        if sensor_poses_c2w is None or images.shape[0] < 2:
            return None, 0.0, 0, "none_insufficient_views"
        image_hw = tuple(images.shape[-2:])
        poses, intrinsics = self._opencv_poses_and_intrinsics(
            sensor_poses_c2w, image_hw=image_hw
        )
        candidate_pairs = self.build_pairs(
            seq_len=int(images.shape[0]),
            pair_mode="adjacent",
            anchor_index=0,
            max_pairs=0,
        )
        pairs = [
            (i, j)
            for i, j in candidate_pairs
            if float(
                self.torch.linalg.norm(
                    poses[i, :3, 3] - poses[j, :3, 3]
                ).item()
            )
            >= self.bootstrap_min_baseline_m
        ]
        if self.max_pairs > 0:
            pairs = pairs[-self.max_pairs :]
        if not pairs:
            return None, 0.0, 0, "none_pure_rotation_or_short_baseline"
        if self.bridge is None:
            self.bridge = self.get_mvsplat_bridge(
                checkpoint_path=self.mvsplat_checkpoint,
                encoder_cfg_path=self.mvsplat_encoder_config,
                device=self.device,
            )
        points_list = []
        weights_list = []
        for i, j in pairs:
            prior = self.bridge.infer_sparse_prior(
                image0=images[i],
                image1=images[j],
                pose0_c2w=poses[i],
                pose1_c2w=poses[j],
                k0_pixel=intrinsics[i],
                k1_pixel=intrinsics[j],
                mvs_image_hw=(self.mvsplat_height, self.mvsplat_width),
                min_opacity=self.min_opacity,
                max_points=self.max_points,
            )
            points_list.append(prior["points_world"].detach().float())
            weights_list.append(prior["point_weights"].detach().float())
        sparse_points, sparse_weights = self.merge_sparse_points(
            points_list=points_list,
            weights_list=weights_list,
            min_weight=self.min_opacity,
            outlier_quantile=self.outlier_quantile,
            max_points=self.max_points,
        )
        hints, coverage = self.sparse_points_to_hints(
            sparse_points=sparse_points,
            point_weights=sparse_weights,
            poses_c2w=poses,
            intrinsics=intrinsics,
            image_hw=image_hw,
            in_chans=6,
            min_weight=self.min_opacity,
            hint_confidence_mode="mask_confidence",
        )
        if hints is None:
            return None, 0.0, len(pairs), "none_empty_mvsplat_prior"
        return hints.to(device=self.device, dtype=images.dtype), coverage, len(pairs), "mvsplat_known_camera"

    def _map_projection_hint(
        self,
        *,
        accumulated_points_world: np.ndarray | None,
        accumulated_confidence: np.ndarray | None,
        current_sensor_pose_c2w: np.ndarray | None,
        image_hw: tuple[int, int],
        dtype,
    ):
        if (
            accumulated_points_world is None
            or current_sensor_pose_c2w is None
            or len(accumulated_points_world) == 0
        ):
            return None, 0.0, "none_empty_accumulated_map"
        points_np = np.asarray(accumulated_points_world, dtype=np.float32).reshape(-1, 3)
        finite = np.isfinite(points_np).all(axis=1)
        confidence_np = None
        if accumulated_confidence is not None:
            confidence_np = np.asarray(accumulated_confidence, dtype=np.float32).reshape(-1)
            if len(confidence_np) != len(points_np):
                raise ValueError("accumulated confidence/point count mismatch")
            finite &= np.isfinite(confidence_np)
        points_np = points_np[finite]
        if confidence_np is not None:
            confidence_np = confidence_np[finite]
        if len(points_np) == 0:
            return None, 0.0, "none_nonfinite_accumulated_map"
        poses, intrinsics = self._opencv_poses_and_intrinsics(
            np.asarray(current_sensor_pose_c2w, dtype=np.float32).reshape(1, 4, 4),
            image_hw=image_hw,
        )
        torch = self.torch
        points = torch.from_numpy(points_np).to(device=self.device, dtype=torch.float32)
        weights = None
        if confidence_np is not None:
            low, high = np.percentile(confidence_np, [5.0, 95.0])
            denominator = max(float(high - low), 1.0e-6)
            normalized = np.clip((confidence_np - low) / denominator, 0.0, 1.0)
            weights = torch.from_numpy(normalized.astype(np.float32)).to(
                device=self.device
            )
        hints, coverage = self.sparse_points_to_hints(
            sparse_points=points,
            point_weights=weights,
            poses_c2w=poses,
            intrinsics=intrinsics,
            image_hw=image_hw,
            in_chans=6,
            min_weight=0.0 if weights is not None else self.min_opacity,
            hint_confidence_mode="mask_confidence",
        )
        if hints is None:
            return None, 0.0, "none_empty_map_projection"
        return hints.to(device=self.device, dtype=dtype), coverage, "accumulated_map_projection"

    def _known_focals(self, width: int, height: int) -> tuple[float, float]:
        """Focal lengths (px) of the resized model grid from the sensor hfov and the per-axis resize factors."""
        sensor_w, sensor_h = self.sensor_image_wh
        f0 = 0.5 * float(sensor_w) / math.tan(math.radians(self.sensor_hfov_deg) * 0.5)
        return f0 * float(width) / float(sensor_w), f0 * float(height) / float(sensor_h)

    def _fixed_geometry(self, export: Dict[str, Any], final_predictions, image_hw: tuple[int, int]):
        """(F-A) depth head + KNOWN intrinsics + matching depth confidence."""
        from stream3r.models.components.utils.geometry import unproject_depth_map_to_point_map
        height, width = image_hw
        fx, fy = self._known_focals(width, height)
        intrinsic = np.asarray([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        depth = final_predictions["depth"][0].detach().cpu().numpy()
        intrinsics = np.repeat(intrinsic[None], len(depth), axis=0)
        world = unproject_depth_map_to_point_map(depth_map=depth, extrinsics_cam=export["extrinsic"], intrinsics_cam=intrinsics)
        conf = final_predictions["depth_conf"][0].detach().cpu().numpy() if final_predictions.get("depth_conf") is not None else export["world_points_conf"]
        return world, conf

    def reconstruct(
        self,
        images_rgb: np.ndarray,
        *,
        sensor_depths_m: np.ndarray | None = None,
        sensor_poses_c2w: np.ndarray | None = None,
        accumulated_points_world: np.ndarray | None = None,
        accumulated_confidence: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        torch = self.torch
        with torch.inference_mode():
            all_images = self._images_to_tensor(images_rgb)
            sensor_hints, sensor_hint_coverage = self._sensor_depth_hints(
                sensor_depths_m,
                image_hw=tuple(all_images.shape[-2:]),
                dtype=all_images.dtype,
            )
            if sensor_hints is not None and sensor_hints.shape[1] != len(all_images):
                raise ValueError("RGB/sensor-depth observation count mismatch")
            late_mvsplat_bootstrap = False
            if self.session is None:
                images = all_images
                poses_for_bootstrap = sensor_poses_c2w
                if poses_for_bootstrap is not None:
                    poses_for_bootstrap = np.asarray(poses_for_bootstrap)[-len(images) :]
                if sensor_hints is not None:
                    depth_hints = sensor_hints
                    hint_coverage = sensor_hint_coverage
                    used_pairs = 0
                    hint_source = "habitat_rgbd_sensor"
                else:
                    depth_hints, hint_coverage, used_pairs, hint_source = (
                        self._bootstrap_hints(images, poses_for_bootstrap)
                    )
                self.bootstrap_views = int(images.shape[0])
            else:
                images = all_images[-1:]
                current_pose = None
                if sensor_poses_c2w is not None:
                    current_pose = np.asarray(sensor_poses_c2w)[-1]
                if sensor_hints is not None:
                    depth_hints = sensor_hints[-1:]
                    hint_coverage = sensor_hint_coverage
                    hint_source = "habitat_rgbd_sensor"
                else:
                    depth_hints, hint_coverage, hint_source = (
                        self._map_projection_hint(
                            accumulated_points_world=accumulated_points_world,
                            accumulated_confidence=accumulated_confidence,
                            current_sensor_pose_c2w=current_pose,
                            image_hw=tuple(images.shape[-2:]),
                            dtype=images.dtype,
                        )
                    )
                used_pairs = 0
                # A target-free in-place scan has no translational baseline,
                # so the first monocular Stream3R estimates may legitimately
                # fail the metric quality gate.  Once navigation supplies a
                # translated image pair, bootstrap MVSplat at that point and
                # feed only its current-frame hint into the persistent stream.
                # This is the intended two-view initialization before online
                # Stream3R accumulation; it uses camera poses, never goals.
                if depth_hints is None and len(all_images) >= 2:
                    poses_for_bootstrap = None
                    if sensor_poses_c2w is not None:
                        poses_for_bootstrap = np.asarray(sensor_poses_c2w)[
                            -len(all_images) :
                        ]
                    (
                        late_hints,
                        late_coverage,
                        late_pairs,
                        late_source,
                    ) = self._bootstrap_hints(all_images, poses_for_bootstrap)
                    used_pairs = int(late_pairs)
                    if late_hints is not None:
                        depth_hints = late_hints[-1:]
                        hint_coverage = float(late_coverage)
                        hint_source = f"late_{late_source}"
                        late_mvsplat_bootstrap = True
                    else:
                        hint_source = f"{hint_source}|late_{late_source}"
            image_hw = tuple(images.shape[-2:])
            final_predictions, session_reused = self._forward_persistent(
                images, depth_hints
            )

            export = self.predictions_to_export_dict(
                predictions=final_predictions,
                image_hw=image_hw,
            )
            current_view = len(export["world_points"]) - 1
            geometry_output = (
                "world_points_from_depth"
                if "world_points_from_depth" in export
                else "world_points"
            )
            fixed_conf = None
            if self.recon_fix != "none" and final_predictions.get("depth") is not None:
                fixed_world, fixed_conf = self._fixed_geometry(export, final_predictions, image_hw)
                export = dict(export)
                export["world_points_from_depth_known_intrinsics"] = fixed_world
                geometry_output = "world_points_from_depth_known_intrinsics"
            points_world = np.asarray(
                export[geometry_output][current_view],
                dtype=np.float32,
            )
            extrinsic_w2c = np.asarray(
                export["extrinsic"][current_view],
                dtype=np.float32,
            )
            rotation = extrinsic_w2c[:, :3]
            translation = extrinsic_w2c[:, 3]
            points_camera = points_world @ rotation.T + translation
            confidence = np.asarray(
                (fixed_conf[current_view] if fixed_conf is not None else export["world_points_conf"][current_view]),
                dtype=np.float32,
            )

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        return {
            "current_points_camera": points_camera,
            "current_confidence": confidence,
            "runtime": {
                "seconds": float(time.perf_counter() - started),
                "frames": int(images.shape[0]),
                "observation_buffer_views": int(len(images_rgb)),
                "mvsplat_pairs": int(used_pairs),
                "hint_coverage": float(hint_coverage),
                "hint_source": hint_source,
                "camera_policy": "habitat_pose_for_hint_and_world_alignment",
                "single_frame_bootstrap": bool(self.bootstrap_views == 1),
                "bootstrap_views": int(self.bootstrap_views),
                "stream_mode": self.stream_mode,
                "stream_session_reused": bool(session_reused),
                "stream_frames_processed": int(self.stream_frames_processed),
                "persistent_stream_session": True,
                "late_mvsplat_bootstrap": bool(late_mvsplat_bootstrap),
                "sensor_depth_hint_coverage": float(sensor_hint_coverage),
                "geometry_output": geometry_output,
                "recon_fix": self.recon_fix,
                "model_input_wh": [int(self.image_width), int(self.image_height)],
                "confidence_source": ("depth_conf" if fixed_conf is not None else "world_points_conf"),
            },
        }
