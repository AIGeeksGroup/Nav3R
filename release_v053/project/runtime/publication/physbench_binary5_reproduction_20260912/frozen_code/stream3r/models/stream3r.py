# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin  # used for model hub

from stream3r.dust3r.utils.misc import freeze_all_params
from stream3r.models.components.aggregator.streamaggregator import STreamAggregator
from stream3r.models.components.heads.camera_head import CameraHead
from stream3r.models.components.heads.dpt_head import DPTHead


class STream3R(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        in_chans=3,
        freeze="none",
        hint_adapter_init_scale=0.0,
        local_hint_fusion=False,
        local_hint_hidden_dim=64,
        pose_uncertainty_fusion=False,
        pose_uncertainty_mass_preserving=False,
        pose_uncertainty_translation_reference=0.626469722201914,
        pose_uncertainty_rotation_reference_deg=16.9579819781286,
        pose_uncertainty_min_scale=0.2,
    ):
        super().__init__()

        self.in_chans = in_chans
        self.hint_in_chans = max(in_chans - 3, 0)
        self.aggregator = STreamAggregator(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            in_chans=3,
            hint_in_chans=self.hint_in_chans,
            hint_adapter_init_scale=hint_adapter_init_scale,
            local_hint_fusion=local_hint_fusion,
            local_hint_hidden_dim=local_hint_hidden_dim,
            pose_uncertainty_fusion=pose_uncertainty_fusion,
            pose_uncertainty_mass_preserving=(
                pose_uncertainty_mass_preserving
            ),
            pose_uncertainty_translation_reference=(
                pose_uncertainty_translation_reference
            ),
            pose_uncertainty_rotation_reference_deg=(
                pose_uncertainty_rotation_reference_deg
            ),
            pose_uncertainty_min_scale=pose_uncertainty_min_scale,
        )
        self.camera_head = CameraHead(dim_in=2 * embed_dim)
        self.point_head = DPTHead(dim_in=2 * embed_dim, output_dim=4, activation="inv_log", conf_activation="expp1")
        self.depth_head = DPTHead(dim_in=2 * embed_dim, output_dim=2, activation="exp", conf_activation="expp1")

        self.set_freeze(freeze)
    
    def set_freeze(self, freeze):
        self.freeze = freeze

        if freeze == "none":
            return

        if freeze == "encoder":
            freeze_all_params([self.aggregator.patch_embed])
            return

        selective_freeze_modes = {
            "backbone",
            "hint_depth",
            "hint_camera",
            "hint_camera_depth",
            "hint_camera_depth_no_local",
            "local_hint_gate",
        }
        if freeze in selective_freeze_modes:
            # Freeze the whole model first, then selectively unfreeze Nav3R.
            freeze_all_params([self])

            if freeze == "local_hint_gate":
                if getattr(self.aggregator, "hint_local_gate", None) is None:
                    raise ValueError(
                        "local_hint_gate freeze mode requires local hint fusion"
                    )
                self.aggregator.hint_local_gate.requires_grad_(True)
                return

            if getattr(self.aggregator, "hint_patch_embed", None) is not None:
                self.aggregator.hint_patch_embed.requires_grad_(True)
            if getattr(self.aggregator, "hint_norm", None) is not None:
                self.aggregator.hint_norm.requires_grad_(True)
            if getattr(self.aggregator, "hint_gate", None) is not None:
                self.aggregator.hint_gate.requires_grad_(True)
            if (
                freeze != "hint_camera_depth_no_local"
                and getattr(self.aggregator, "hint_local_gate", None) is not None
            ):
                self.aggregator.hint_local_gate.requires_grad_(True)
            if freeze in {
                "hint_camera",
                "hint_camera_depth",
                "hint_camera_depth_no_local",
            }:
                self.camera_head.requires_grad_(True)
            if freeze in {
                "hint_depth",
                "hint_camera_depth",
                "hint_camera_depth_no_local",
            }:
                self.depth_head.requires_grad_(True)
            return

        if freeze not in {"none", "encoder", *selective_freeze_modes}:
            raise ValueError(f"Unsupported freeze mode: {freeze}")

    def forward(
        self,
        images: torch.Tensor,
        depth_hints: torch.Tensor = None,
        pose_uncertainty: torch.Tensor = None,
        mode: str = "causal",
        aggregator_kv_cache_list: List[List[torch.Tensor]] = None,
        camera_head_kv_cache_list: List[List[List[torch.Tensor]]] = None,
    ):
        """
        Forward pass of the STream3R model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            depth_hints (torch.Tensor): Optional sparse geometric hints with shape
                [S, C_hint, H, W] or [B, S, C_hint, H, W], in the same resolution as input images.
            pose_uncertainty (torch.Tensor): Optional calibrated translation
                and rotation uncertainty with shape [B, S, 2].
            mode (str): Global attention mode, could be either "causal", "window", "full"
            aggregator_kv_cache_list (List[List[torch.Tensor]]): List of cached key-value pairs for
                each global attention layer of the aggregator
            camera_head_kv_cache_list (List[List[List[torch.Tensor]]]): List of cached key-value pairs for 
                each iterations and each attention layer of the camera head

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization
        """
        list_of_views_input = not isinstance(images, torch.Tensor)
        if list_of_views_input:
            # The dataset returns normalized list-of-view dictionaries during both
            # training and Lightning validation. Conversion must not depend on
            # ``self.training`` because Lightning sets the model to eval mode.
            if depth_hints is None and len(images) > 0 and "depth_hint" in images[0]:
                depth_hints = torch.stack([view["depth_hint"] for view in images], dim=1)
            images = torch.stack([view["img"] for view in images], dim=1)

        if self.training or list_of_views_input:
            images = (images + 1.) / 2.

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        if depth_hints is not None:
            if len(depth_hints.shape) == 4:
                depth_hints = depth_hints.unsqueeze(0)
            if len(depth_hints.shape) != 5:
                raise ValueError(
                    "depth_hints must have shape [S, C_hint, H, W] or [B, S, C_hint, H, W], "
                    f"got {tuple(depth_hints.shape)}"
                )
            if depth_hints.shape[0] != images.shape[0] or depth_hints.shape[1] != images.shape[1]:
                raise ValueError(
                    "depth_hints batch/sequence dims must match images, "
                    f"got hints {tuple(depth_hints.shape[:2])} vs images {tuple(images.shape[:2])}"
                )

            # Resize hints if necessary.
            if depth_hints.shape[-2:] != images.shape[-2:]:
                bsz, seq, c_hint, _, _ = depth_hints.shape
                depth_hints = F.interpolate(
                    depth_hints.reshape(bsz * seq, c_hint, *depth_hints.shape[-2:]),
                    size=images.shape[-2:],
                    mode="nearest",
                ).reshape(bsz, seq, c_hint, *images.shape[-2:])

        extra_channels = self.hint_in_chans
        if extra_channels < 0:
            raise ValueError(f"in_chans must be >= 3, got {self.in_chans}")

        hint_channels = None
        if extra_channels > 0:
            if depth_hints is None:
                hint_channels = torch.zeros(
                    (images.shape[0], images.shape[1], extra_channels, images.shape[-2], images.shape[-1]),
                    device=images.device,
                    dtype=images.dtype,
                )
            else:
                hint_channels = depth_hints.to(device=images.device, dtype=images.dtype)
                if hint_channels.shape[2] == 1 and extra_channels == 2:
                    # Common Nav3R setting: depth + validity mask.
                    hint_mask = (hint_channels > 0).to(hint_channels.dtype)
                    hint_channels = torch.cat([hint_channels, hint_mask], dim=2)
                elif hint_channels.shape[2] == 1 and extra_channels > 1:
                    hint_channels = hint_channels.repeat(1, 1, extra_channels, 1, 1)
                elif hint_channels.shape[2] != extra_channels:
                    raise ValueError(
                        f"Expected {extra_channels} hint channels for in_chans={self.in_chans}, "
                        f"but got {hint_channels.shape[2]}"
                    )

        rgb_images = images[:, :, :3]

        if aggregator_kv_cache_list is not None:
            aggregated_tokens_list, patch_start_idx, aggregator_kv_cache_list = self.aggregator(
                rgb_images,
                mode=mode,
                kv_cache_list=aggregator_kv_cache_list,
                hint_channels=hint_channels,
                pose_uncertainty=pose_uncertainty,
            )
        else:
            aggregated_tokens_list, patch_start_idx = self.aggregator(
                rgb_images,
                mode=mode,
                hint_channels=hint_channels,
                pose_uncertainty=pose_uncertainty,
            )

        predictions = {}

        with torch.autocast(device_type=next(self.parameters()).device.type, dtype=torch.float32):
            if self.camera_head is not None:
                if camera_head_kv_cache_list is not None:
                    pose_enc_list, camera_head_kv_cache_list = self.camera_head(aggregated_tokens_list, mode=mode, kv_cache_list=camera_head_kv_cache_list)
                else:
                    pose_enc_list = self.camera_head(aggregated_tokens_list, mode=mode)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                if self.training or list_of_views_input:
                    predictions["pose_enc_list"] = pose_enc_list

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list, images=rgb_images, patch_start_idx=patch_start_idx
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=rgb_images, patch_start_idx=patch_start_idx
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

        if aggregator_kv_cache_list is not None:
            predictions["aggregator_kv_cache_list"] = aggregator_kv_cache_list
        
        if camera_head_kv_cache_list is not None:
            predictions["camera_head_kv_cache_list"] = camera_head_kv_cache_list

        if not self.training:
            predictions["images"] = rgb_images

        return predictions
