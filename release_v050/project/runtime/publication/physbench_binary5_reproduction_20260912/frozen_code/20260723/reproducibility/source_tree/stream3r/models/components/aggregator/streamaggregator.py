# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
from torch.utils.checkpoint import checkpoint

from stream3r.models.components.layers import PatchEmbed
from stream3r.models.components.layers.block import Block
from stream3r.models.components.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from stream3r.models.components.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
from nav3r.bridge.pose_uncertainty import (
    calibrate_mass_preserving_pose_reliability,
    fuse_pose_reliability_into_confidence,
)

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]


@torch.no_grad()
def summarize_local_hint_gate(
    confidence: torch.Tensor,
    local_gate: torch.Tensor,
    present: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Summarize whether local fusion actually follows sparse-hint confidence."""
    if confidence.shape != local_gate.shape or confidence.shape != present.shape:
        raise ValueError("confidence, local_gate and present must share a shape")
    valid = present.bool()
    zero = local_gate.detach().sum() * 0.0
    if not valid.any():
        return {"mean": zero, "low": zero, "high": zero, "correlation": zero}

    valid_confidence = confidence.detach().float()[valid]
    valid_gate = local_gate.detach().float()[valid]
    order = torch.argsort(valid_confidence)
    quartile_size = max(1, int(order.numel()) // 4)
    low = valid_gate[order[:quartile_size]].mean()
    high = valid_gate[order[-quartile_size:]].mean()
    centered_confidence = valid_confidence - valid_confidence.mean()
    centered_gate = valid_gate - valid_gate.mean()
    denominator = torch.sqrt(
        centered_confidence.square().sum() * centered_gate.square().sum()
    )
    correlation = (
        (centered_confidence * centered_gate).sum() / denominator.clamp_min(1e-8)
        if denominator > 1e-8
        else zero
    )
    return {
        "mean": valid_gate.mean(),
        "low": low,
        "high": high,
        "correlation": correlation,
    }


class STreamAggregator(nn.Module):
    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        in_chans=3,
        hint_in_chans=0,
        hint_adapter_init_scale=0.0,
        local_hint_fusion=False,
        local_hint_hidden_dim=64,
        pose_uncertainty_fusion=False,
        pose_uncertainty_mass_preserving=False,
        pose_uncertainty_translation_reference=0.626469722201914,
        pose_uncertainty_rotation_reference_deg=16.9579819781286,
        pose_uncertainty_min_scale=0.2,
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
    ):
        super().__init__()

        self.in_chans = in_chans
        self.hint_in_chans = max(int(hint_in_chans), 0)
        self.local_hint_fusion = bool(local_hint_fusion)
        self.pose_uncertainty_fusion = bool(pose_uncertainty_fusion)
        self.pose_uncertainty_mass_preserving = bool(
            pose_uncertainty_mass_preserving
        )
        self.pose_uncertainty_translation_reference = float(
            pose_uncertainty_translation_reference
        )
        self.pose_uncertainty_rotation_reference_deg = float(
            pose_uncertainty_rotation_reference_deg
        )
        self.pose_uncertainty_min_scale = float(pose_uncertainty_min_scale)
        if self.pose_uncertainty_fusion and not self.local_hint_fusion:
            raise ValueError(
                "pose_uncertainty_fusion requires local_hint_fusion"
            )
        if (
            self.pose_uncertainty_mass_preserving
            and not self.pose_uncertainty_fusion
        ):
            raise ValueError(
                "pose_uncertainty_mass_preserving requires "
                "pose_uncertainty_fusion"
            )
        if self.pose_uncertainty_translation_reference <= 0:
            raise ValueError(
                "pose_uncertainty_translation_reference must be positive"
            )
        if self.pose_uncertainty_rotation_reference_deg <= 0:
            raise ValueError(
                "pose_uncertainty_rotation_reference_deg must be positive"
            )
        if not 0.0 <= self.pose_uncertainty_min_scale <= 1.0:
            raise ValueError("pose_uncertainty_min_scale must be in [0,1]")
        self.__build_patch_embed__(
            patch_embed,
            img_size,
            patch_size,
            num_register_tokens,
            embed_dim=embed_dim,
            in_chans=in_chans,
        )

        if self.hint_in_chans > 0:
            # Keep a lightweight hint-only branch to preserve RGB backbone behavior.
            self.hint_patch_embed = PatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=self.hint_in_chans,
                embed_dim=embed_dim,
            )
            self.hint_norm = nn.LayerNorm(embed_dim)
            self.hint_gate = nn.Parameter(torch.tensor(float(hint_adapter_init_scale)))
            if self.local_hint_fusion:
                hidden_dim = max(8, int(local_hint_hidden_dim))
                self.hint_local_gate = nn.Sequential(
                    nn.LayerNorm(2 * embed_dim),
                    nn.Linear(2 * embed_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, 1),
                )
                # The first forward pass is confidence-calibrated and does not
                # contain a random learned residual. Training then learns local
                # visual corrections without disturbing a pretrained backbone.
                nn.init.zeros_(self.hint_local_gate[-1].weight)
                nn.init.zeros_(self.hint_local_gate[-1].bias)
            else:
                self.hint_local_gate = None
        else:
            self.hint_patch_embed = None
            self.hint_norm = None
            self.hint_gate = None
            self.hint_local_gate = None
        self.last_hint_local_gate_mean = None
        self.last_hint_local_gate_coverage = None
        self.last_hint_local_gate = None
        self.last_hint_local_gate_for_loss = None
        self.last_hint_local_gate_low_confidence_mean = None
        self.last_hint_local_gate_high_confidence_mean = None
        self.last_hint_local_confidence_gate_correlation = None
        self.last_pose_hint_reliability_mean = None
        self.last_pose_hint_reliability_min = None
        self.last_pose_hint_reliability_max = None
        self.last_pose_hint_gate_mass_relative_error = None

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        self.patch_start_idx = 1 + num_register_tokens

        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name,
                torch.FloatTensor(value).view(1, 1, 3, 1, 1),
                persistent=False,
            )

    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        in_chans=3,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=1024,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """

        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                embed_dim=embed_dim,
            )
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                in_chans=in_chans,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)
    
    def _create_attn_mask(self, S: int, P: int, mode: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        N = S * P
        mask = torch.zeros((N, N), dtype=dtype, device=device)
        
        if mode == "causal":
            for i in range(S):
                curr_view_start = i * P
                curr_view_end = (i + 1) * P
                mask[curr_view_start:curr_view_end, curr_view_end:] = float('-inf')        
        elif mode == "window":
            window_size = 5
            for i in range(S):
                curr_view_start = i * P
                curr_view_end = (i + 1) * P
                mask[curr_view_start:curr_view_end, P:] = float('-inf')
                start_view = max(1, i - window_size + 1)
                mask[curr_view_start:curr_view_end, start_view*P:(i+1)*P] = 0
        elif mode == "full":
            mask = None
        else:
            raise NotImplementedError(f"Unknown attention mode: {mode}")

        return mask

    def forward(
        self,
        images: torch.Tensor,
        mode: str = "causal",
        kv_cache_list: List[List[torch.Tensor]] = None,
        hint_channels: torch.Tensor = None,
        pose_uncertainty: torch.Tensor = None,
    ) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, C, H, W], in range [0, 1].
                B: batch size, S: sequence length, C: channels, H: height, W: width
            mode (str): Global attention mode, could be either "causal", "window" or "full"
            kv_cache_list (List[List[torch.Tensor]]): List of cached key-value pairs for
                each global attention layer of the aggregator
            pose_uncertainty (torch.Tensor): Optional calibrated translation
                and rotation uncertainty with shape [B, S, 2].

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape
        self.last_hint_local_gate = None
        self.last_hint_local_gate_for_loss = None
        self.last_pose_hint_reliability_mean = None
        self.last_pose_hint_reliability_min = None
        self.last_pose_hint_reliability_max = None
        self.last_pose_hint_gate_mass_relative_error = None

        if C_in != self.in_chans:
            raise ValueError(f"Expected {self.in_chans} input channels, got {C_in}")
        if C_in < 3:
            raise ValueError("STreamAggregator expects at least 3 channels (RGB).")

        # Normalize RGB channels using ImageNet stats and pass hint channels through.
        rgb = (images[:, :, :3] - self._resnet_mean) / self._resnet_std
        if C_in > 3:
            images = torch.cat([rgb, images[:, :, 3:]], dim=2)
        else:
            images = rgb

        # Reshape to [B*S, C, H, W] for patch embedding
        images = images.view(B * S, C_in, H, W)

        patch_tokens = self.patch_embed(images)

        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        if self.hint_in_chans > 0 and hint_channels is not None:
            if hint_channels.ndim != 5:
                raise ValueError(
                    "hint_channels must be [B, S, C_hint, H, W], "
                    f"got {tuple(hint_channels.shape)}"
                )
            if hint_channels.shape[0] != B or hint_channels.shape[1] != S:
                raise ValueError(
                    "hint_channels batch/sequence dims must match images, "
                    f"got hints {tuple(hint_channels.shape[:2])} vs images {(B, S)}"
                )
            if hint_channels.shape[2] != self.hint_in_chans:
                raise ValueError(
                    f"Expected hint channels={self.hint_in_chans}, got {hint_channels.shape[2]}"
                )
            if hint_channels.shape[-2:] != (H, W):
                raise ValueError(
                    "hint_channels spatial size must match images, "
                    f"got hints {tuple(hint_channels.shape[-2:])} vs images {(H, W)}"
                )

            hints = hint_channels.view(B * S, self.hint_in_chans, H, W)
            hint_tokens = self.hint_patch_embed(hints)
            if isinstance(hint_tokens, dict):
                hint_tokens = hint_tokens["x_norm_patchtokens"]
            if hint_tokens.shape != patch_tokens.shape:
                raise ValueError(
                    "hint token shape mismatch: "
                    f"{tuple(hint_tokens.shape)} vs {tuple(patch_tokens.shape)}"
                )
            hint_tokens = self.hint_norm(hint_tokens)
            if self.hint_local_gate is not None:
                if self.hint_in_chans >= 3:
                    validity = hints[:, 1:2].clamp(0.0, 1.0)
                    confidence = hints[:, 2:3].clamp(0.0, 1.0)
                elif self.hint_in_chans == 2:
                    validity = (hints[:, :1] > 0).to(hints.dtype)
                    confidence = hints[:, 1:2].clamp(0.0, 1.0)
                else:
                    validity = (hints[:, :1] > 0).to(hints.dtype)
                    confidence = validity

                pooled_validity = F.avg_pool2d(
                    validity.float(), kernel_size=self.patch_size, stride=self.patch_size
                ).flatten(2).transpose(1, 2)
                pooled_confidence = F.avg_pool2d(
                    (validity * confidence).float(),
                    kernel_size=self.patch_size,
                    stride=self.patch_size,
                ).flatten(2).transpose(1, 2)
                pooled_confidence = pooled_confidence / pooled_validity.clamp_min(1e-6)
                present = (pooled_validity > 0).to(pooled_confidence.dtype)
                if pooled_confidence.shape[1] != hint_tokens.shape[1]:
                    raise ValueError(
                        "Local hint-gate patch count mismatch: "
                        f"{pooled_confidence.shape[1]} vs {hint_tokens.shape[1]}"
                    )
                features = torch.cat(
                    [patch_tokens.float(), hint_tokens.float()], dim=-1
                )
                residual_logit = self.hint_local_gate(features)
                base = pooled_confidence.clamp(1e-4, 1.0 - 1e-4)
                if self.pose_uncertainty_fusion:
                    if pose_uncertainty is None:
                        raise ValueError(
                            "pose_uncertainty_fusion requires pose_uncertainty [B,S,2]"
                        )
                    if tuple(pose_uncertainty.shape) != (B, S, 2):
                        raise ValueError(
                            "pose_uncertainty must have shape "
                            f"{(B, S, 2)}, got {tuple(pose_uncertainty.shape)}"
                        )
                    effective_uncertainty = pose_uncertainty.to(
                        device=base.device,
                        dtype=base.dtype,
                    )
                    if self.pose_uncertainty_mass_preserving:
                        (
                            calibrated,
                            pose_reliability,
                            mass_relative_error,
                        ) = calibrate_mass_preserving_pose_reliability(
                            base,
                            residual_logit,
                            present,
                            effective_uncertainty,
                            translation_reference=(
                                self.pose_uncertainty_translation_reference
                            ),
                            rotation_reference_deg=(
                                self.pose_uncertainty_rotation_reference_deg
                            ),
                            min_scale=self.pose_uncertainty_min_scale,
                        )
                        self.last_pose_hint_gate_mass_relative_error = (
                            mass_relative_error.detach()
                        )
                    else:
                        base, pose_reliability = (
                            fuse_pose_reliability_into_confidence(
                                base,
                                effective_uncertainty,
                                translation_reference=(
                                    self.pose_uncertainty_translation_reference
                                ),
                                rotation_reference_deg=(
                                    self.pose_uncertainty_rotation_reference_deg
                                ),
                                min_scale=self.pose_uncertainty_min_scale,
                            )
                        )
                    self.last_pose_hint_reliability_mean = (
                        pose_reliability.detach().mean()
                    )
                    self.last_pose_hint_reliability_min = (
                        pose_reliability.detach().min()
                    )
                    self.last_pose_hint_reliability_max = (
                        pose_reliability.detach().max()
                    )
                if not (
                    self.pose_uncertainty_fusion
                    and self.pose_uncertainty_mass_preserving
                ):
                    calibrated = torch.sigmoid(
                        torch.logit(base) + residual_logit
                    )
                # A confidence of 0.5 preserves the global-gate magnitude;
                # high/low confidence can amplify/attenuate individual patches.
                local_gate = present * (2.0 * calibrated)
                self.last_hint_local_gate = local_gate.detach()
                self.last_hint_local_gate_for_loss = local_gate
                hint_tokens = hint_tokens * local_gate.to(hint_tokens.dtype)
                gate_summary = summarize_local_hint_gate(
                    pooled_confidence, local_gate, present
                )
                self.last_hint_local_gate_mean = gate_summary["mean"]
                self.last_hint_local_gate_coverage = present.detach().mean()
                self.last_hint_local_gate_low_confidence_mean = gate_summary["low"]
                self.last_hint_local_gate_high_confidence_mean = gate_summary["high"]
                self.last_hint_local_confidence_gate_correlation = gate_summary[
                    "correlation"
                ]
            gate = torch.tanh(self.hint_gate).to(dtype=patch_tokens.dtype)
            patch_tokens = patch_tokens + gate * hint_tokens.to(dtype=patch_tokens.dtype)

        _, P, C = patch_tokens.shape

        # Expand camera and register tokens to match batch size and sequence length
        is_anchor_exist = kv_cache_list is None or kv_cache_list[0][0] is None
        camera_token = slice_expand_and_flatten(self.camera_token, B, S, is_anchor_exist=is_anchor_exist)
        register_token = slice_expand_and_flatten(self.register_token, B, S, is_anchor_exist=is_anchor_exist)

        # Concatenate special tokens with patch tokens
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

        if self.patch_start_idx > 0:
            # do not use position embedding for special tokens (camera and register tokens)
            # so set pos to 0 for the special tokens
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        # update P because we added special tokens
        _, P, C = tokens.shape

        attn_mask = None
        if kv_cache_list is None:
            attn_mask = self._create_attn_mask(S, P, mode, tokens.dtype, tokens.device)

        frame_idx = 0
        global_idx = 0
        output_list = []

        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos
                    )
                elif attn_type == "global":
                    if kv_cache_list is not None:
                        kv_cache = kv_cache_list[global_idx]
                        tokens, global_idx, global_intermediates, kv_cache = self._process_global_attention(
                            tokens, B, S, P, C, global_idx, pos=pos, attn_mask=attn_mask, kv_cache=kv_cache
                        )
                        kv_cache_list[global_idx-1] = kv_cache
                    else:
                        tokens, global_idx, global_intermediates = self._process_global_attention(
                            tokens, B, S, P, C, global_idx, pos=pos, attn_mask=attn_mask
                        )
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")

            for i in range(len(frame_intermediates)):
                # concat frame and global intermediates, [B x S x P x 2C]
                concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                output_list.append(concat_inter)

        del concat_inter
        del frame_intermediates
        del global_intermediates

        if kv_cache_list is not None:
            return output_list, self.patch_start_idx, kv_cache_list
        else:
            return output_list, self.patch_start_idx

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            tokens = checkpoint(
                self.frame_blocks[frame_idx],
                tokens,
                pos,
                use_reentrant=False
            )
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None, attn_mask=None, kv_cache=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []

        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if kv_cache is not None:
                tokens, kv_cache = checkpoint(
                    self.global_blocks[global_idx],
                    tokens,
                    pos,
                    attn_mask,
                    kv_cache,
                    use_reentrant=False
                )
            else:
                tokens = checkpoint(
                    self.global_blocks[global_idx],
                    tokens,
                    pos,
                    attn_mask,
                    use_reentrant=False
                )
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        if kv_cache is not None:
            return tokens, global_idx, intermediates, kv_cache

        return tokens, global_idx, intermediates


def slice_expand_and_flatten(token_tensor, B, S, is_anchor_exist=False):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
       followed by (S-1) second-position tokens
    5) Flattens to (B*S, X, C) for processing

    Returns:
        torch.Tensor: Processed tokens with shape (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    if is_anchor_exist:
        query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    else:
        query = token_tensor[:, 1:, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined
