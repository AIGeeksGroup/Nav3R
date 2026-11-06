from __future__ import annotations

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
    ) -> None:
        import torch
        from stream3r.models.components.utils.pose_enc import (
            pose_encoding_to_extri_intri,
        )

        from nav3r.stream_session import StreamSession
        from nav3r.visualization.utils import (
            build_pairs,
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
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.mvsplat_width = int(mvsplat_width)
        self.mvsplat_height = int(mvsplat_height)
        self.max_pairs = int(max_pairs)
        self.min_opacity = float(min_opacity)
        self.max_points = int(max_points)
        self.outlier_quantile = float(outlier_quantile)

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

    def _images_to_tensor(self, images_rgb: np.ndarray):
        images = np.asarray(images_rgb, dtype=np.uint8)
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

    def _forward(self, images, depth_hints=None):
        session = self.StreamSession(self.model, mode="causal")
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
                predictions = session.forward_stream(image_i)
            else:
                predictions = session.forward_stream(
                    image_i,
                    depth_hints=hint_i,
                )
        session.clear()
        if predictions is None:
            raise RuntimeError("zplusm returned no predictions")
        return predictions

    def reconstruct(self, images_rgb: np.ndarray) -> Dict[str, Any]:
        started = time.perf_counter()
        torch = self.torch
        with torch.inference_mode():
            images = self._images_to_tensor(images_rgb)
            image_hw = tuple(images.shape[-2:])
            first_predictions = self._forward(images)
            hint_coverage = 0.0
            used_pairs = 0
            depth_hints = None

            if images.shape[0] >= 2:
                extrinsic_3x4, intrinsics = (
                    self.pose_encoding_to_extri_intri(
                        first_predictions["pose_enc"],
                        image_size_hw=image_hw,
                    )
                )
                seq_len = int(images.shape[0])
                extrinsic = (
                    torch.eye(4, device=self.device, dtype=torch.float32)
                    .unsqueeze(0)
                    .repeat(seq_len, 1, 1)
                )
                extrinsic[:, :3, :4] = extrinsic_3x4[0].float()
                poses_c2w = torch.linalg.inv(extrinsic)
                intrinsics_s = intrinsics[0].float()

                if self.bridge is None:
                    self.bridge = self.get_mvsplat_bridge(
                        checkpoint_path=self.mvsplat_checkpoint,
                        encoder_cfg_path=self.mvsplat_encoder_config,
                        device=self.device,
                    )
                pairs = self.build_pairs(
                    seq_len=seq_len,
                    pair_mode="adjacent",
                    anchor_index=0,
                    max_pairs=0,
                )
                if self.max_pairs > 0:
                    pairs = pairs[-self.max_pairs :]
                used_pairs = len(pairs)

                points_list = []
                weights_list = []
                for i, j in pairs:
                    prior = self.bridge.infer_sparse_prior(
                        image0=images[i],
                        image1=images[j],
                        pose0_c2w=poses_c2w[i],
                        pose1_c2w=poses_c2w[j],
                        k0_pixel=intrinsics_s[i],
                        k1_pixel=intrinsics_s[j],
                        mvs_image_hw=(
                            self.mvsplat_height,
                            self.mvsplat_width,
                        ),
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
                if sparse_points.shape[0] > 0:
                    depth_hints, hint_coverage = self.sparse_points_to_hints(
                        sparse_points=sparse_points,
                        point_weights=sparse_weights,
                        poses_c2w=poses_c2w,
                        intrinsics=intrinsics_s,
                        image_hw=image_hw,
                        in_chans=6,
                        min_weight=self.min_opacity,
                        hint_confidence_mode="mask_confidence",
                    )
                    if depth_hints is not None:
                        depth_hints = depth_hints.to(
                            device=self.device,
                            dtype=images.dtype,
                        )

            if depth_hints is None:
                final_predictions = first_predictions
            else:
                del first_predictions
                final_predictions = self._forward(images, depth_hints)

            export = self.predictions_to_export_dict(
                predictions=final_predictions,
                image_hw=image_hw,
            )
            current_view = len(export["world_points"]) - 1
            points_world = np.asarray(
                export["world_points"][current_view],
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
                export["world_points_conf"][current_view],
                dtype=np.float32,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        return {
            "current_points_camera": points_camera,
            "current_confidence": confidence,
            "runtime": {
                "seconds": float(time.perf_counter() - started),
                "frames": int(len(images_rgb)),
                "mvsplat_pairs": int(used_pairs),
                "hint_coverage": float(hint_coverage),
                "camera_policy": "estimated_from_zplusm_first_pass",
                "single_frame_bootstrap": bool(len(images_rgb) == 1),
            },
        }
