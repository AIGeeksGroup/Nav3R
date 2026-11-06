#!/usr/bin/env python3
"""Persistent MTU3D/Nav3R inference worker for the HM3D ObjectNav A/B test.

The worker owns all large models on one GPU.  It accepts RGB-D observation
windows through remote-local NPZ files, builds online MTU3D candidates, and
returns a model-selected object/frontier waypoint.  Goal coordinates are not
part of its request schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)


def cpu_clone(value: Any) -> Any:
    """Detach a nested inference payload for an auditable training cache."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_clone(item) for item in value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mtu3d-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--fastsam-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-source", type=Path, required=True)
    parser.add_argument("--fastsam-source-parent", type=Path, required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--mvsplat-checkpoint", type=Path, required=True)
    parser.add_argument("--mvsplat-config", type=Path, required=True)
    parser.add_argument("--policy", choices=("mtu3d_baseline", "nav3r_zplusm_mtu3d"), required=True)
    parser.add_argument("--maximum-cumulative-points", type=int, default=131_072)
    parser.add_argument("--cumulative-voxel-m", type=float, default=0.03)
    parser.add_argument("--minimum-scale-matches", type=int, default=128)
    parser.add_argument("--reconstruction-window-views", type=int, default=2)
    parser.add_argument("--sensor-hfov-deg", type=float, default=42.0)
    parser.add_argument(
        "--maximum-current-view-point-median-error-m", type=float, default=0.15
    )
    parser.add_argument(
        "--zplusm-stream-mode", choices=("causal", "window"), default="window"
    )
    parser.add_argument(
        "--training-cache-root",
        type=Path,
        help=(
            "Optional decision-synchronous PTv3/MTU3D cache output. This is "
            "a training-only artifact and never contains ObjectNav goal coordinates."
        ),
    )
    parser.add_argument(
        "--collector-baseline-policy",
        action="store_true",
        help=(
            "Build and save the online point branch, but execute the frozen "
            "MTU3D baseline policy while collecting training decisions."
        ),
    )
    return parser.parse_args()


def _agent_state(sensor_pose_c2w: np.ndarray, agent_position: np.ndarray) -> Any:
    pose = np.asarray(sensor_pose_c2w, dtype=np.float64)
    sensor_state = SimpleNamespace(
        position=pose[:3, 3].copy(),
        rotation=pose[:3, :3].copy(),
    )
    return SimpleNamespace(
        position=np.asarray(agent_position, dtype=np.float64).copy(),
        sensor_states={"color_sensor": sensor_state},
    )


def _load_adapter_state(
    system: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    """Strict loader matching the released adapter-training script."""
    named = dict(system.named_parameters())
    trainable = {name for name, value in named.items() if value.requires_grad}
    if set(state) != trainable:
        missing = sorted(trainable - set(state))
        unexpected = sorted(set(state) - trainable)
        raise RuntimeError(
            f"adapter state mismatch: missing={missing}, unexpected={unexpected}"
        )
    with torch.no_grad():
        for name, value in state.items():
            named[name].copy_(value.to(named[name].device))


class CumulativeZPlusM:
    def __init__(self, *, provider: Any, maximum_points: int, voxel_m: float, minimum_scale_matches: int) -> None:
        self.provider = provider
        self.maximum_points = int(maximum_points)
        self.voxel_m = float(voxel_m)
        self.minimum_scale_matches = int(minimum_scale_matches)
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)

    def reset(self) -> None:
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)
        self.confidence = np.empty((0,), dtype=np.float32)
        self.provider.reset()

    def _merge(self, points: np.ndarray, colors: np.ndarray, confidence: np.ndarray) -> None:
        points = np.concatenate((self.points, points.astype(np.float32)), axis=0)
        colors = np.concatenate((self.colors, colors.astype(np.uint8)), axis=0)
        confidence = np.concatenate((self.confidence, confidence.astype(np.float32)), axis=0)
        grid = np.floor(points / self.voxel_m).astype(np.int64)
        quality_order = np.argsort(-confidence, kind="stable")
        _, first = np.unique(grid[quality_order], axis=0, return_index=True)
        selected = quality_order[first]
        if len(selected) > self.maximum_points:
            selected = selected[
                np.argsort(-confidence[selected], kind="stable")[: self.maximum_points]
            ]
        selected_grid = grid[selected]
        selected = selected[
            np.lexsort((selected_grid[:, 2], selected_grid[:, 1], selected_grid[:, 0]))
        ]
        self.points = points[selected]
        self.colors = colors[selected]
        self.confidence = confidence[selected]

    def _reprojection_audit(
        self,
        points_world: np.ndarray,
        current_depth_m: np.ndarray,
        current_sensor_pose_c2w: np.ndarray,
    ) -> dict[str, Any]:
        """Compare the persistent world map with the current Habitat depth.

        A z-buffer keeps only the nearest accumulated point at every pixel, so
        points hidden behind the current surface are not counted as geometry
        errors.  This metric is audit-only and never changes map acceptance.
        """
        depth = np.asarray(current_depth_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"Habitat depth must be HxW, got {depth.shape}")
        height, width = depth.shape
        points = np.asarray(points_world, dtype=np.float32).reshape(-1, 3)
        valid_depth = (
            np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
        )
        empty = {
            "map_point_count": int(len(points)),
            "projected_point_count": 0,
            "evaluated_pixel_count": 0,
            "valid_depth_pixel_count": int(valid_depth.sum()),
            "depth_coverage_fraction": 0.0,
            "mean_m": None,
            "median_m": None,
            "p90_m": None,
            "rmse_m": None,
            "within_0_05m_fraction": 0.0,
            "within_0_10m_fraction": 0.0,
            "within_0_20m_fraction": 0.0,
        }
        if not len(points):
            return empty
        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        # Row-vector inverse of world = camera_gl @ R.T + t.
        camera_gl = (points - pose[:3, 3]) @ pose[:3, :3]
        camera_cv = np.stack(
            (camera_gl[:, 0], -camera_gl[:, 1], -camera_gl[:, 2]), axis=1
        )
        z = camera_cv[:, 2]
        focal = 0.5 * float(width) / np.tan(
            np.deg2rad(float(self.provider.sensor_hfov_deg)) * 0.5
        )
        finite = np.isfinite(camera_cv).all(axis=1) & (z > 0.05) & (z < 5.0)
        safe_z = np.where(finite, z, 1.0)
        columns = np.rint(
            focal * camera_cv[:, 0] / safe_z + (float(width) - 1.0) * 0.5
        ).astype(np.int64)
        rows = np.rint(
            focal * camera_cv[:, 1] / safe_z + (float(height) - 1.0) * 0.5
        ).astype(np.int64)
        visible = (
            finite
            & (columns >= 0)
            & (columns < width)
            & (rows >= 0)
            & (rows < height)
        )
        if not visible.any():
            return empty
        linear = rows[visible] * width + columns[visible]
        z_buffer = np.full(height * width, np.inf, dtype=np.float32)
        np.minimum.at(z_buffer, linear, z[visible])
        z_buffer = z_buffer.reshape(height, width)
        evaluated = np.isfinite(z_buffer) & valid_depth
        error = np.abs(z_buffer[evaluated] - depth[evaluated]).astype(np.float64)
        if not len(error):
            return {
                **empty,
                "projected_point_count": int(visible.sum()),
            }
        return {
            "map_point_count": int(len(points)),
            "projected_point_count": int(visible.sum()),
            "evaluated_pixel_count": int(evaluated.sum()),
            "valid_depth_pixel_count": int(valid_depth.sum()),
            "depth_coverage_fraction": float(
                evaluated.sum() / max(valid_depth.sum(), 1)
            ),
            "mean_m": float(error.mean()),
            "median_m": float(np.median(error)),
            "p90_m": float(np.percentile(error, 90.0)),
            "rmse_m": float(np.sqrt(np.mean(error**2))),
            "within_0_05m_fraction": float(np.mean(error <= 0.05)),
            "within_0_10m_fraction": float(np.mean(error <= 0.10)),
            "within_0_20m_fraction": float(np.mean(error <= 0.20)),
        }

    def update(
        self,
        images_rgb: np.ndarray,
        current_depth_m: np.ndarray,
        sensor_poses_c2w: np.ndarray,
    ) -> dict[str, Any]:
        poses = np.asarray(sensor_poses_c2w, dtype=np.float32)
        if poses.ndim != 3 or poses.shape[-2:] != (4, 4):
            raise ValueError(
                f"sensor_poses_c2w must be [S,4,4], got {poses.shape}"
            )
        if len(poses) != len(images_rgb):
            raise ValueError(
                "sensor pose/image count mismatch: "
                f"{len(poses)} vs {len(images_rgb)}"
            )
        current_sensor_pose_c2w = poses[-1]
        result = self.provider.reconstruct(
            images_rgb,
            sensor_poses_c2w=poses,
            accumulated_points_world=self.points,
            accumulated_confidence=self.confidence,
        )
        points_camera = np.asarray(result["current_points_camera"], dtype=np.float32)
        confidence = np.asarray(result["current_confidence"], dtype=np.float32)
        if points_camera.shape[-1] != 3 or confidence.shape != points_camera.shape[:-1]:
            raise ValueError(
                f"zplusm point/confidence mismatch: {points_camera.shape}, {confidence.shape}"
            )
        height, width = points_camera.shape[:2]
        depth = cv2.resize(
            np.asarray(current_depth_m, dtype=np.float32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        predicted_depth = points_camera[..., 2]
        finite = (
            np.isfinite(predicted_depth)
            & np.isfinite(depth)
            & np.isfinite(confidence)
            & (predicted_depth > 1.0e-4)
            & (depth > 0.05)
            & (depth < 5.0)
            & (confidence > 1.0e-5)
        )
        if finite.any():
            confidence_floor = float(np.percentile(confidence[finite], 50.0))
            scale_mask = finite & (confidence >= confidence_floor)
        else:
            scale_mask = finite
        scale_matches = int(scale_mask.sum())
        if scale_matches < self.minimum_scale_matches:
            raise ValueError(
                f"only {scale_matches} RGB-D/zplusm scale matches; need {self.minimum_scale_matches}"
            )
        ratios = depth[scale_mask] / predicted_depth[scale_mask]
        ratios = ratios[np.isfinite(ratios) & (ratios > 0.05) & (ratios < 20.0)]
        if len(ratios) < self.minimum_scale_matches:
            raise ValueError("insufficient finite zplusm metric-scale ratios")
        scale = float(np.median(ratios))
        rows, columns = np.indices((height, width), dtype=np.float32)
        focal = 0.5 * float(width) / np.tan(
            np.deg2rad(float(self.provider.sensor_hfov_deg)) * 0.5
        )
        # Keep zplusm's reconstructed depth/confidence, but enforce Habitat's
        # known camera rays.  Reusing zplusm-estimated x/y with the official
        # sensor pose mixes two camera calibrations and bends the world map.
        predicted_metric_depth = predicted_depth * scale
        metric_camera_grid = np.stack(
            (
                (columns - (float(width) - 1.0) * 0.5)
                * predicted_metric_depth
                / focal,
                (rows - (float(height) - 1.0) * 0.5)
                * predicted_metric_depth
                / focal,
                predicted_metric_depth,
            ),
            axis=-1,
        )
        aligned_depth_error = np.abs(predicted_metric_depth - depth)[finite]
        reference_camera = np.stack(
            (
                (columns - (float(width) - 1.0) * 0.5) * depth / focal,
                (rows - (float(height) - 1.0) * 0.5) * depth / focal,
                depth,
            ),
            axis=-1,
        )
        aligned_point_error = np.linalg.norm(
            metric_camera_grid - reference_camera, axis=-1
        )[finite]

        def summarize_error(values: np.ndarray) -> dict[str, float]:
            values = np.asarray(values, dtype=np.float64)
            if len(values) == 0:
                return {
                    "mean_m": float("nan"),
                    "median_m": float("nan"),
                    "p90_m": float("nan"),
                    "rmse_m": float("nan"),
                    "within_0_05m_fraction": 0.0,
                    "within_0_10m_fraction": 0.0,
                    "within_0_20m_fraction": 0.0,
                }
            return {
                "mean_m": float(values.mean()),
                "median_m": float(np.median(values)),
                "p90_m": float(np.percentile(values, 90.0)),
                "rmse_m": float(np.sqrt(np.mean(values**2))),
                "within_0_05m_fraction": float(np.mean(values <= 0.05)),
                "within_0_10m_fraction": float(np.mean(values <= 0.10)),
                "within_0_20m_fraction": float(np.mean(values <= 0.20)),
            }

        metric_camera = metric_camera_grid.reshape(-1, 3)
        valid = finite.reshape(-1)
        metric_camera = metric_camera[valid]
        conf = confidence.reshape(-1)[valid]
        current_rgb = cv2.resize(
            np.asarray(images_rgb[-1], dtype=np.uint8),
            (width, height),
            interpolation=cv2.INTER_AREA,
        ).reshape(-1, 3)[valid]
        # zplusm exports OpenCV camera axes (+x right, +y down, +z forward).
        # Habitat uses OpenGL camera axes (+x right, +y up, -z forward).
        points_gl = np.stack(
            (metric_camera[:, 0], -metric_camera[:, 1], -metric_camera[:, 2]),
            axis=1,
        )
        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        points_world = points_gl @ pose[:3, :3].T + pose[:3, 3]
        finite_world = np.isfinite(points_world).all(axis=1) & np.isfinite(conf)
        historical_reprojection = self._reprojection_audit(
            self.points, current_depth_m, current_sensor_pose_c2w
        )
        self._merge(points_world[finite_world], current_rgb[finite_world], conf[finite_world])
        cumulative_reprojection = self._reprojection_audit(
            self.points, current_depth_m, current_sensor_pose_c2w
        )
        return {
            **result["runtime"],
            "rgbd_scale": scale,
            "metric_geometry_policy": (
                "zplusm_depth_confidence_reprojected_with_known_habitat_K_pose"
            ),
            "zplusm_estimated_xy_used_for_world_map": False,
            "scale_match_count": scale_matches,
            "window_points": int(finite_world.sum()),
            "cumulative_points": int(len(self.points)),
            "current_view_valid_pixels": int(finite.sum()),
            "current_view_depth_error_after_metric_scale": summarize_error(
                aligned_depth_error
            ),
            "current_view_point_error_after_metric_scale": summarize_error(
                aligned_point_error
            ),
            "historical_map_reprojection_before_merge": historical_reprojection,
            "cumulative_map_reprojection_after_merge": cumulative_reprojection,
        }


def main() -> None:
    args = parse_args()
    if args.maximum_current_view_point_median_error_m <= 0:
        raise ValueError(
            "maximum-current-view-point-median-error-m must be positive"
        )
    root = args.root.resolve()
    mtu3d_root = args.mtu3d_root.resolve()
    for path in (
        root,
        mtu3d_root,
        args.stage1_checkpoint,
        args.stage2_checkpoint,
        args.sonata_checkpoint,
        args.adapter,
        args.fastsam_checkpoint,
        args.sonata_source,
        args.fastsam_source_parent,
        args.zplusm_weights,
        args.mvsplat_checkpoint,
        args.mvsplat_config,
    ):
        if not path.exists():
            raise FileNotFoundError(path)
    for path in (
        str(root),
        str(mtu3d_root),
        str(mtu3d_root / "hm3d-online"),
        str(args.sonata_source.resolve()),
        str(args.fastsam_source_parent.resolve()),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.chdir(mtu3d_root / "hm3d-online")

    from data_utils import PQ3DModel
    from nav3r.integration.mtu3d_ptv3_bridge import (
        MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
        MTU3DPTV3System,
        configure_frozen_adapter_training,
        load_original_mtu3d_checkpoint,
        transform_mtu3d_hm3d_locations_to_agent_frame,
    )
    from nav3r.integration.mtu3d_ptv3_point_memory_lora import (
        MTU3DPTV3PointMemoryLoRASystem,
        configure_frozen_point_memory_lora_training,
    )
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package

    device = torch.device("cuda:0")
    legacy_expected = {
        "point_token_count": 256,
        "spatial_residual_token_count": 1024,
        "global_semantic_bottleneck_size": 64,
        "point_memory_append_enabled": False,
        "global_semantic_ground_only": False,
        "spatial_decision_residual_only": True,
        "global_semantic_residual_enabled": True,
        "spatial_residual_enabled": True,
        "local_spatial_decision_only": True,
        "spatial_query_coordinate_frame": (
            "fixed_reference_agent_metric_x_right_y_forward_z_up"
        ),
        "stage2_coordinate_frame": "official_world",
        "mtu3d_stage2_checkpoint_sha256": sha256_file(args.stage2_checkpoint),
    }
    adapter_payload: dict[str, Any] = {}
    observed = None
    calibration: dict[str, Any] = {}
    bridge_architecture = "baseline"
    point_token_count = 256
    if args.policy == "nav3r_zplusm_mtu3d":
        adapter_payload = torch.load(
            args.adapter, map_location="cpu", weights_only=True
        )
        bridge_architecture = str(
            adapter_payload.get("bridge_architecture", "legacy_adapter")
        )
        if bridge_architecture == "independent_point_memory_lora":
            point_token_count = int(adapter_payload.get("point_token_count", 0))
            if not 16 <= point_token_count <= 2048:
                raise RuntimeError(
                    "invalid point_token_count in frozen adapter metadata: "
                    f"{point_token_count}"
                )
            audit = adapter_payload.get("independent_point_memory_audit") or {}
            expected = {
                "bridge_architecture": "independent_point_memory_lora",
                "point_token_count": point_token_count,
                "point_memory_append_enabled": False,
                "spatial_query_coordinate_frame": (
                    "fixed_reference_agent_metric_x_right_y_forward_z_up"
                ),
                "stage2_coordinate_frame": "official_world",
                "mtu3d_stage2_checkpoint_sha256": sha256_file(
                    args.stage2_checkpoint
                ),
            }
            observed = {key: adapter_payload.get(key) for key in expected}
            if observed != expected:
                raise RuntimeError(
                    f"point-memory adapter mismatch: {observed} != {expected}"
                )
            audit_expected = {
                "layer_indices": [2, 3],
                "lora_rank": 8,
                "lora_alpha": 8.0,
                "point_tokens_appended_to_mv": False,
            }
            audit_observed = {key: audit.get(key) for key in audit_expected}
            if audit_observed != audit_expected:
                raise RuntimeError(
                    "point-memory LoRA audit mismatch: "
                    f"{audit_observed} != {audit_expected}"
                )
            observed = {**observed, "independent_point_memory_audit": audit}
        elif bridge_architecture == "legacy_adapter":
            observed = {
                key: adapter_payload.get(key) for key in legacy_expected
            }
            if observed != legacy_expected:
                raise RuntimeError(
                    "legacy adapter architecture mismatch: "
                    f"{observed} != {legacy_expected}"
                )
        else:
            raise RuntimeError(
                f"unsupported adapter bridge architecture: {bridge_architecture}"
            )
        calibration = adapter_payload.get("logit_calibration") or {}

    model = PQ3DModel(
        str(args.stage1_checkpoint.resolve().parent),
        str(args.stage2_checkpoint.resolve().parent),
        min_decision_num=3,
        fastsam_checkpoint=str(args.fastsam_checkpoint.resolve()),
    )
    checkpoint_report = load_original_mtu3d_checkpoint(
        model.pq3d_stage2,
        args.stage2_checkpoint,
        allowed_missing_keys=MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS,
    )
    for parameter in model.pq3d_stage1.parameters():
        parameter.requires_grad = False
    for parameter in model.pq3d_stage2.parameters():
        parameter.requires_grad = False
    model.pq3d_stage1.eval()
    model.pq3d_stage2.eval()

    system = None
    provider = None
    cumulative = None
    point_cache: dict[str, Any] | None = None
    point_reference_pose_c2w: np.ndarray | None = None
    last_accepted_point_runtime: dict[str, Any] | None = None
    reconstruction_error: str | None = None
    current_episode_identity = ""
    active_decision_index = -1
    last_training_cache_path: str | None = None
    if args.training_cache_root is not None:
        args.training_cache_root.mkdir(parents=True, exist_ok=True)
        if args.policy != "nav3r_zplusm_mtu3d":
            raise ValueError("training-cache collection requires the online point policy")
    if args.collector_baseline_policy and args.training_cache_root is None:
        raise ValueError("collector-baseline-policy requires --training-cache-root")
    if args.policy == "nav3r_zplusm_mtu3d":
        point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
            checkpoint=str(args.sonata_checkpoint.resolve()),
            download_root=str(args.sonata_checkpoint.resolve().parent),
            hidden_size=768,
            num_tokens=point_token_count,
            spatial_residual_num_tokens=(
                point_token_count
                if bridge_architecture == "independent_point_memory_lora"
                else 1024
            ),
            freeze_backbone=True,
            enable_flash=False,
            patch_size=128,
            shuffle_orders=False,
            deterministic_inference_seed=20260805,
            initial_fusion_scale=0.10,
        ).to(device)
        if bridge_architecture == "independent_point_memory_lora":
            system = MTU3DPTV3PointMemoryLoRASystem(
                point_encoder,
                model.pq3d_stage2,
                rank=8,
                alpha=8.0,
                layer_indices=(2, 3),
            ).to(device)
            configure_frozen_point_memory_lora_training(system)
        else:
            system = MTU3DPTV3System(
                point_encoder,
                model.pq3d_stage2,
                enable_spatial_residual=True,
                enable_global_semantic_residual=True,
                append_point_tokens=False,
                point_decision_residual_enabled=True,
                global_semantic_decision_residual_enabled=False,
                require_aligned_spatial_query_locs=True,
                local_spatial_decision_only=True,
                global_semantic_bottleneck_size=64,
                initial_residual_fusion_scale=0.10,
            ).to(device)
            configure_frozen_adapter_training(system)
        state = adapter_payload.get("state_dict", adapter_payload)
        _load_adapter_state(system, state)
        system.configure_logit_calibration(
            enabled=bool(calibration.get("enabled", False)),
            ground_temperature=float(calibration.get("ground_temperature", 1.0)),
            ground_bias=float(calibration.get("ground_bias", 0.0)),
            decision_temperature=float(calibration.get("decision_temperature", 1.0)),
        )
        system.eval()
        from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider

        provider = ZPlusMGeometryProvider(
            weights_path=args.zplusm_weights,
            mvsplat_checkpoint=args.mvsplat_checkpoint,
            mvsplat_encoder_config=args.mvsplat_config,
            device="cuda:0",
            image_width=518,
            image_height=392,
            max_pairs=6,
            min_opacity=0.2,
            max_points=120_000,
            outlier_quantile=0.99,
            stream_mode=args.zplusm_stream_mode,
            sensor_hfov_deg=args.sensor_hfov_deg,
        )
        cumulative = CumulativeZPlusM(
            provider=provider,
            maximum_points=args.maximum_cumulative_points,
            voxel_m=args.cumulative_voxel_m,
            minimum_scale_matches=args.minimum_scale_matches,
        )

    def apply_calibration(output: dict[str, Any]) -> dict[str, Any]:
        if not bool(calibration.get("enabled", False)):
            return output
        ground_temperature = float(calibration.get("ground_temperature", 1.0))
        ground_bias = float(calibration.get("ground_bias", 0.0))
        decision_temperature = float(calibration.get("decision_temperature", 1.0))
        for key in ("ground_logits", "og3d_logits"):
            if key in output:
                output[key] = (output[key] + ground_bias) / ground_temperature
        if "decision_logits" in output:
            output["decision_logits"] = output["decision_logits"] / decision_temperature
        return output

    def stage2_runner(batch: dict[str, Any], latest_state: Any) -> dict[str, Any]:
        nonlocal point_cache, point_reference_pose_c2w
        nonlocal last_training_cache_path
        # Preserve the official online MTU3D coordinate contract: candidates
        # and accumulated objects remain in HM3D world coordinates.  The
        # selected target is therefore already a Habitat-world waypoint.
        official_world_batch = dict(batch)
        baseline = model.pq3d_stage2(dict(official_world_batch))
        if system is None or point_cache is None:
            output = apply_calibration(baseline)
            output["nav3r_point_branch_active"] = False
        else:
            if point_reference_pose_c2w is None:
                raise RuntimeError(
                    "PTv3 point cache has no synchronized reference pose"
                )
            spatial_locations = {
                "query_locs": official_world_batch["query_locs"].clone()
            }
            transform_mtu3d_hm3d_locations_to_agent_frame(
                spatial_locations,
                torch.as_tensor(
                    point_reference_pose_c2w,
                    device=official_world_batch["query_locs"].device,
                    dtype=official_world_batch["query_locs"].dtype,
                ),
                keys=("query_locs",),
            )
            official_world_batch["ptv3_query_locs"] = spatial_locations[
                "query_locs"
            ]
            if args.collector_baseline_policy:
                # Training rollouts follow the frozen baseline.  The online
                # ZPlusM/PTv3 state is still built and bound to this exact
                # decision below, so labels cannot accidentally reuse a
                # scene-level or future point cache.
                output = {
                    key: value.clone() if torch.is_tensor(value) else value
                    for key, value in baseline.items()
                }
                output["nav3r_point_branch_active"] = False
                output["nav3r_point_branch_available_for_training"] = True
            else:
                output = system.forward_from_point_cache(
                    official_world_batch, point_cache, baseline_output=baseline
                )
            expected_ground = (
                baseline["ground_logits"]
                if args.collector_baseline_policy
                else system.logit_calibrator.ground(baseline["ground_logits"])
            )
            ground_difference = (output["ground_logits"] - expected_ground).abs()
            finite_ground_difference = ground_difference[
                torch.isfinite(ground_difference)
            ]
            output["nav3r_ground_max_abs_delta"] = (
                finite_ground_difference.max()
                if finite_ground_difference.numel()
                else ground_difference.new_zeros(())
            )
            output["nav3r_ground_argmax_equal"] = bool(
                torch.equal(
                    output["ground_logits"].argmax(dim=-1),
                    expected_ground.argmax(dim=-1),
                )
            )
            expected_decision = (
                baseline["decision_logits"]
                if args.collector_baseline_policy
                else system.logit_calibrator.decision(
                    baseline["decision_logits"]
                )
            )
            difference = (output["decision_logits"] - expected_decision).abs()
            output["nav3r_decision_max_abs_delta"] = difference.max()
            output["nav3r_decision_argmax_equal"] = bool(
                torch.equal(
                    output["decision_logits"].argmax(dim=-1),
                    expected_decision.argmax(dim=-1),
                )
            )
            output["nav3r_point_branch_active"] = not args.collector_baseline_policy
            output["nav3r_spatial_query_locs_source"] = (
                "point_cache_synchronized_reference_camera"
            )
            if args.training_cache_root is not None:
                if active_decision_index < 0 or not current_episode_identity:
                    raise RuntimeError("training cache has no active decision identity")
                cache_path = args.training_cache_root / (
                    f"{current_episode_identity}_{active_decision_index:04d}.pt"
                )
                temporary_path = cache_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "schema": "nav3r-online-decision-cache/v20",
                        "episode_identity_sha256": current_episode_identity,
                        "decision_index": int(active_decision_index),
                        "goal_coordinates_in_artifact": False,
                        "rollout_policy": "frozen_mtu3d_baseline",
                        "batch": cpu_clone(official_world_batch),
                        "point_cache": cpu_clone(point_cache),
                        "point_reference_pose_c2w_opengl": np.asarray(
                            point_reference_pose_c2w, dtype=np.float32
                        ),
                        "baseline_ground_logits": baseline[
                            "ground_logits"
                        ].detach().cpu(),
                        "baseline_decision_logits": baseline[
                            "decision_logits"
                        ].detach().cpu(),
                    },
                    temporary_path,
                )
                os.replace(temporary_path, cache_path)
                last_training_cache_path = str(cache_path.resolve())
        output["_nav3r_agent_frame_output"] = False
        return output

    model.stage2_runner = stage2_runner
    ready = {
        "type": "ready",
        "policy": args.policy,
        "device": str(device),
        "goal_coordinates_supported": False,
        "point_branch": args.policy == "nav3r_zplusm_mtu3d",
        "adapter_used": args.policy == "nav3r_zplusm_mtu3d",
        "training_cache_collection": args.training_cache_root is not None,
        "collector_rollout_policy": (
            "frozen_mtu3d_baseline" if args.collector_baseline_policy else None
        ),
        "architecture": observed,
        "bridge_architecture": bridge_architecture,
        "reconstruction_protocol": {
            "persistent_episode_stream_session": bool(provider is not None),
            "stream_mode": (
                provider.stream_mode if provider is not None else None
            ),
            "bootstrap_views": int(args.reconstruction_window_views),
            "incremental_new_views_per_update": 1,
            "historical_dense_predictions_retained": False,
            "temporal_state_retained_in_kv_cache": bool(provider is not None),
            "accumulated_map_projection_used_as_depth_hint": bool(
                provider is not None
            ),
            "habitat_depth_role": (
                "metric_scale_and_geometry_evaluation_only"
                if provider is not None
                else None
            ),
            "goal_information_used_for_reconstruction": False,
            "maximum_current_view_point_median_error_m": float(
                args.maximum_current_view_point_median_error_m
            ),
        },
        "checkpoint_report": checkpoint_report,
        "stage2_coordinate_frame": "official_world",
        "hashes": {
            "mtu3d_stage1": sha256_file(args.stage1_checkpoint),
            "mtu3d_stage2": sha256_file(args.stage2_checkpoint),
            "sonata": sha256_file(args.sonata_checkpoint),
            "adapter": (
                sha256_file(args.adapter)
                if args.policy == "nav3r_zplusm_mtu3d"
                else None
            ),
            "fastsam": sha256_file(args.fastsam_checkpoint),
            "zplusm": sha256_file(args.zplusm_weights),
        },
    }
    emit(ready)

    preprocess = PTV3PreprocessConfig(
        grid_size_m=0.02,
        max_points=131_072,
        min_points=128,
        min_confidence=1.0e-5,
        confidence_percentile=25.0,
        max_range_m=12.0,
    )

    def update_point_branch(
        images: np.ndarray,
        depths: np.ndarray,
        poses: np.ndarray,
    ) -> dict[str, Any] | None:
        nonlocal point_cache, point_reference_pose_c2w
        nonlocal last_accepted_point_runtime, reconstruction_error
        if cumulative is None:
            return None
        # A two-view reconstruction is a candidate update, not permission to
        # destroy an already valid cumulative map.  Keep the previous arrays
        # and PTv3 cache until the candidate clears the same 128-voxel gate
        # used by the released adapter.  CumulativeZPlusM._merge replaces its
        # arrays instead of mutating them, so retaining these references is an
        # atomic rollback for a rejected window.
        previous_points = cumulative.points
        previous_colors = cumulative.colors
        previous_confidence = cumulative.confidence
        candidate_runtime = None
        try:
            reconstruction_images = images[-args.reconstruction_window_views :]
            reconstruction_poses = poses[-len(reconstruction_images) :]
            zplusm_runtime = cumulative.update(
                reconstruction_images, depths[-1], reconstruction_poses
            )
            candidate_runtime = dict(zplusm_runtime)
            point_median_error = float(
                zplusm_runtime[
                    "current_view_point_error_after_metric_scale"
                ]["median_m"]
            )
            if (
                not np.isfinite(point_median_error)
                or point_median_error
                > args.maximum_current_view_point_median_error_m
            ):
                raise ValueError(
                    "Current-view point median error "
                    f"{point_median_error:.6f}m exceeds "
                    f"{args.maximum_current_view_point_median_error_m:.6f}m"
                )
            package = {
                "point_cloud_world": cumulative.points,
                "point_colors_uint8": cumulative.colors,
                "point_confidence": cumulative.confidence,
            }
            # Preflight with min_points=1 to measure low-quality candidates
            # without padding or lowering the formal 128-voxel safety floor.
            prepared = prepare_sonata_from_sim3_aligned_navr1_package(
                package,
                sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                reference_camera_c2w_opengl=poses[-1],
                config=replace(preprocess, min_points=1),
                normal_neighbors=16,
            )
            trusted_voxels = int(prepared["metadata"]["output_voxels"])
            if trusted_voxels < preprocess.min_points:
                raise ValueError(
                    f"Only {trusted_voxels} trusted voxels remain; at least "
                    f"{preprocess.min_points} are required"
                )
            zplusm_runtime = {
                **zplusm_runtime,
                "zplusm_input_views": int(len(reconstruction_images)),
                "decision_history_views_available": int(len(images)),
                "ptv3_trusted_points_before_voxelization": int(
                    prepared["metadata"]["trusted_points_before_voxelization"]
                ),
                "ptv3_trusted_voxels": trusted_voxels,
                "ptv3_minimum_trusted_voxels": int(preprocess.min_points),
                "zplusm_update_accepted": True,
                "zplusm_update_rejected_reason": None,
            }
            point_input = numpy_ptv3_to_torch(prepared, device=device)
            with torch.inference_mode():
                cache = system.point_encoder.encode_frozen_backbone(point_input)
            point_cache = {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in cache.items()
            }
            point_reference_pose_c2w = np.asarray(
                poses[-1], dtype=np.float32
            ).copy()
            zplusm_runtime["ptv3_reference_camera_c2w_opengl"] = (
                point_reference_pose_c2w.astype(float).tolist()
            )
            last_accepted_point_runtime = dict(zplusm_runtime)
            reconstruction_error = None
            return zplusm_runtime
        except Exception as error:
            cumulative.points = previous_points
            cumulative.colors = previous_colors
            cumulative.confidence = previous_confidence
            rejected_reason = f"{type(error).__name__}: {error}"
            reconstruction_error = None
            candidate_voxels = 0
            message = str(error)
            if message.startswith("Only ") and " trusted voxels remain" in message:
                try:
                    candidate_voxels = int(message.split()[1])
                except (IndexError, ValueError):
                    candidate_voxels = 0
            runtime = dict(candidate_runtime or last_accepted_point_runtime or {})
            runtime.update(
                {
                    "zplusm_input_views": int(
                        min(len(images), args.reconstruction_window_views)
                    ),
                    "decision_history_views_available": int(len(images)),
                    "zplusm_update_accepted": False,
                    "zplusm_update_rejected_reason": rejected_reason,
                    "candidate_ptv3_trusted_voxels": candidate_voxels,
                    "ptv3_minimum_trusted_voxels": int(preprocess.min_points),
                    "retained_previous_point_cache": point_cache is not None,
                    "cumulative_points": int(len(cumulative.points)),
                    "stream_state_advanced_despite_map_rejection": bool(
                        candidate_runtime is not None
                    ),
                }
            )
            return runtime

    for line in sys.stdin:
        try:
            request = json.loads(line)
            request_type = request.get("type")
            if request_type == "close":
                emit({"type": "closed"})
                break
            if request_type == "reset":
                model.reset()
                point_cache = None
                point_reference_pose_c2w = None
                last_accepted_point_runtime = None
                reconstruction_error = None
                current_episode_identity = str(request.get("episode_identity", ""))
                active_decision_index = -1
                last_training_cache_path = None
                if cumulative is not None:
                    cumulative.reset()
                emit({"type": "reset", "episode_identity": request.get("episode_identity")})
                continue
            if request_type not in ("decide", "scan_update"):
                raise ValueError(f"unsupported request type: {request_type}")
            started = time.perf_counter()
            npz_path = Path(request["observation_npz"])
            with np.load(npz_path, allow_pickle=False) as data:
                images = np.asarray(data["rgb"], dtype=np.uint8)
                depths = np.asarray(data["depth"], dtype=np.float32)
                poses = np.asarray(data["sensor_pose_c2w"], dtype=np.float32)
                agent_positions = np.asarray(data["agent_position"], dtype=np.float32)
            geometry_update_requested = bool(request.get("update_geometry", True))
            if geometry_update_requested:
                zplusm_runtime = update_point_branch(images, depths, poses)
            else:
                zplusm_runtime = dict(last_accepted_point_runtime or {})
                zplusm_runtime.update(
                    {
                        "zplusm_update_requested": False,
                        "zplusm_update_skipped_reason": (
                            "current RGB-D was already accumulated by scan_update"
                        ),
                        "retained_previous_point_cache": point_cache is not None,
                    }
                )
            if request_type == "scan_update":
                emit(
                    {
                        "type": "scan_update",
                        "scan_index": int(request["scan_index"]),
                        "navigation_decision_invoked": False,
                        "goal_category_used": False,
                        "goal_coordinates_used": False,
                        "point_branch_active": bool(
                            args.policy == "nav3r_zplusm_mtu3d"
                            and point_cache is not None
                        ),
                        "zplusm_runtime": zplusm_runtime,
                        "zplusm_error": reconstruction_error,
                        "worker_seconds": float(time.perf_counter() - started),
                    }
                )
                continue
            if args.policy == "nav3r_zplusm_mtu3d" and point_cache is None:
                rejected = (zplusm_runtime or {}).get(
                    "zplusm_update_rejected_reason", "no accepted reconstruction"
                )
                raise RuntimeError(
                    "ZPlusM/PTv3 has no quality-gated point cache before a "
                    f"navigation decision: {rejected}"
                )
            states = [
                _agent_state(pose, position)
                for pose, position in zip(poses, agent_positions)
            ]
            frontiers = np.asarray(request["frontiers_world"], dtype=np.float32).reshape(-1, 3)
            deterministic_seed = int.from_bytes(
                hashlib.sha256(
                    f"{current_episode_identity}|{int(request['decision_index'])}".encode(
                        "utf-8"
                    )
                ).digest()[:4],
                "little",
            )
            random.seed(deterministic_seed)
            np.random.seed(deterministic_seed)
            torch.manual_seed(deterministic_seed)
            torch.cuda.manual_seed_all(deterministic_seed)
            active_decision_index = int(request["decision_index"])
            last_training_cache_path = None
            result = model.decision(
                list(images),
                list(depths),
                states,
                list(frontiers),
                str(request.get("goal_prompt", request["goal_category"])),
                int(request["decision_index"]),
                return_details=True,
            )
            target, is_object, details = result
            details["nav3r_point_branch_active"] = bool(
                args.policy == "nav3r_zplusm_mtu3d"
                and point_cache is not None
                and not args.collector_baseline_policy
            )
            details["nav3r_point_branch_available_for_training"] = bool(
                args.collector_baseline_policy and point_cache is not None
            )
            details["official_goal_category"] = str(request["goal_category"])
            details["goal_prompt"] = str(
                request.get("goal_prompt", request["goal_category"])
            )
            details["sensor_rgbd_view_count"] = int(len(images))
            details["training_cache_path"] = last_training_cache_path
            details["collector_rollout_policy"] = (
                "frozen_mtu3d_baseline"
                if args.collector_baseline_policy
                else None
            )
            emit(
                {
                    "type": "decision",
                    "target_world": np.asarray(target, dtype=float).tolist(),
                    "is_object_target": bool(is_object),
                    "details": details,
                    "zplusm_runtime": zplusm_runtime,
                    "zplusm_error": reconstruction_error,
                    "worker_seconds": float(time.perf_counter() - started),
                    "goal_coordinates_used": False,
                }
            )
        except Exception as error:
            import traceback

            traceback.print_exc(file=sys.stderr)
            emit(
                {
                    "type": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "goal_coordinates_used": False,
                }
            )


if __name__ == "__main__":
    main()
