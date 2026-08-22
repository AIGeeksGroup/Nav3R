"""Checkpoint-compatible PTv3 fusion for MTU3D's Query3DVLE backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, MutableMapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ptv3_token_encoder import PTV3TokenEncoder


MTU3D_COMMIT = "c10335ce8effd881e481a5f669add7d040aec947"
MTU3D_HIDDEN_SIZE = 768
MTU3D_ORIGINAL_MEMORIES = ("prompt", "mv", "vocab")
MTU3D_OVON_TEXT_GOAL_ALLOWED_MISSING_KEYS = (
    "image_encoder.input_feat_proj.0.bias",
    "image_encoder.input_feat_proj.0.weight",
    "image_encoder.input_feat_proj.1.bias",
    "image_encoder.input_feat_proj.1.weight",
)


def habitat_opengl_c2w_to_agent_transform(
    camera_to_world: torch.Tensor,
) -> torch.Tensor:
    """Convert Habitat/OpenGL camera pose to x-right/y-forward/z-up w2a.

    Habitat camera axes are x-right, y-up and z-back.  The returned transform
    maps simulator world positions into the same current-agent metric frame as
    the zplusm/PTv3 bridge: x-right, y-forward and z-up.
    """

    pose = torch.as_tensor(camera_to_world)
    squeeze = pose.ndim == 2
    if squeeze:
        pose = pose.unsqueeze(0)
    if pose.ndim != 3 or pose.shape[-2:] != (4, 4):
        raise ValueError(
            f"camera_to_world must be [4,4] or [B,4,4], got {tuple(pose.shape)}"
        )
    camera_gl_to_agent = pose.new_tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    ).expand(pose.shape[0], -1, -1)
    rotation = torch.bmm(camera_gl_to_agent, pose[:, :3, :3].transpose(1, 2))
    translation = -torch.bmm(rotation, pose[:, :3, 3:4]).squeeze(-1)
    result = torch.eye(4, dtype=pose.dtype, device=pose.device).repeat(
        pose.shape[0], 1, 1
    )
    result[:, :3, :3] = rotation
    result[:, :3, 3] = translation
    return result[0] if squeeze else result


def transform_mtu3d_hm3d_locations_to_agent_frame(
    data_dict: MutableMapping[str, torch.Tensor],
    habitat_camera_to_world: torch.Tensor,
    *,
    keys: tuple[str, ...] = ("query_locs", "seg_center"),
) -> MutableMapping[str, torch.Tensor]:
    """Align MTU3D HM3D x/z/y locations with the current PTv3 agent frame."""

    for key in keys:
        if key not in data_dict:
            continue
        locations = data_dict[key]
        if locations.ndim != 3 or locations.shape[-1] < 3:
            raise ValueError(f"{key} must be [B,N,D>=3], got {tuple(locations.shape)}")
        reordered = locations.clone()
        # MTU3D converts Habitat [x,y,z] annotations to [x,z,y] (z-up).
        # Convert back to Habitat world axes before applying the camera pose.
        reordered[:, :, :3] = locations[:, :, [0, 2, 1]]
        data_dict[key] = reordered
    world_to_agent = habitat_opengl_c2w_to_agent_transform(
        habitat_camera_to_world
    )
    return transform_mtu3d_locations_to_agent_frame(
        data_dict, world_to_agent, keys=keys
    )


def transform_mtu3d_locations_to_agent_frame(
    data_dict: MutableMapping[str, torch.Tensor],
    world_to_agent: torch.Tensor,
    *,
    keys: tuple[str, ...] = ("query_locs", "seg_center"),
) -> MutableMapping[str, torch.Tensor]:
    """Align MTU3D object/frontier locations with egocentric PTv3 tokens.

    ``world_to_agent`` must already use the common z-up metric convention.  It
    is normally derived from the synchronized simulator/reconstruction pose;
    camera-axis conversion belongs in the reconstruction bridge, not here.
    Box sizes (the optional last three channels) are deliberately unchanged.
    """

    transform = torch.as_tensor(world_to_agent)
    if transform.ndim == 2:
        transform = transform.unsqueeze(0)
    if transform.ndim != 3 or transform.shape[-2:] != (4, 4):
        raise ValueError(
            f"world_to_agent must be [4,4] or [B,4,4], got {tuple(transform.shape)}"
        )
    for key in keys:
        if key not in data_dict:
            continue
        locations = data_dict[key]
        if locations.ndim != 3 or locations.shape[-1] < 3:
            raise ValueError(f"{key} must be [B,N,D>=3], got {tuple(locations.shape)}")
        current_transform = transform.to(device=locations.device, dtype=locations.dtype)
        if current_transform.shape[0] == 1 and locations.shape[0] != 1:
            current_transform = current_transform.expand(locations.shape[0], -1, -1)
        if current_transform.shape[0] != locations.shape[0]:
            raise ValueError(
                f"Transform batch {current_transform.shape[0]} does not match {key} batch {locations.shape[0]}"
            )
        rotated = torch.bmm(locations[:, :, :3], current_transform[:, :3, :3].transpose(1, 2))
        translated = rotated + current_transform[:, None, :3, 3]
        aligned = locations.clone()
        aligned[:, :, :3] = translated
        data_dict[key] = aligned
    return data_dict


def append_to_mtu3d_visual_memory(
    visual_feat: torch.Tensor,
    visual_mask: torch.Tensor,
    visual_pos: torch.Tensor,
    *,
    point_feat: torch.Tensor,
    point_valid: torch.Tensor,
    point_locs: torch.Tensor,
    coord_encoder: nn.Module,
    box_encoder: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append PTv3 tokens to MTU3D's pretrained ``mv`` K/V sequence.

    ``visual_mask`` uses PyTorch attention semantics (``True`` means masked),
    while ``point_valid`` uses the Nav3R export convention (``True`` is valid).
    """

    if point_feat.ndim != 3 or point_feat.shape[-1] != MTU3D_HIDDEN_SIZE:
        raise ValueError(
            f"point_feat must be [B,T,{MTU3D_HIDDEN_SIZE}], got {tuple(point_feat.shape)}"
        )
    if point_valid.shape != point_feat.shape[:2]:
        raise ValueError(
            f"point_valid must be {tuple(point_feat.shape[:2])}, got {tuple(point_valid.shape)}"
        )
    if point_locs.shape[:2] != point_feat.shape[:2] or point_locs.shape[-1] not in (3, 6):
        raise ValueError(
            "point_locs must be [B,T,3] or [B,T,6] and align with point_feat"
        )
    if point_locs.shape[-1] == 3:
        point_locs = torch.cat((point_locs, torch.zeros_like(point_locs)), dim=-1)
    point_pos = coord_encoder(point_locs[:, :, :3]) + box_encoder(
        point_locs[:, :, 3:6]
    )
    return (
        torch.cat((visual_feat, point_feat), dim=1),
        torch.cat((visual_mask, point_valid.logical_not()), dim=1),
        torch.cat((visual_pos, point_pos), dim=1),
    )


def add_ptv3_tokens_to_mtu3d_batch(
    data_dict: MutableMapping[str, torch.Tensor],
    point_output: Mapping[str, torch.Tensor],
) -> MutableMapping[str, torch.Tensor]:
    """Attach independently encoded 3D tokens to an MTU3D input batch.

    The patched Query3DVLE appends these tokens to its existing ``mv`` visual
    memory.  Masks follow the repository convention here: ``True`` means valid.
    """

    tokens = point_output["point_tokens"]
    mask = point_output["point_token_mask"]
    locs = point_output["point_token_locs"]
    if tokens.ndim != 3 or tokens.shape[-1] != MTU3D_HIDDEN_SIZE:
        raise ValueError(
            f"Expected point tokens [B,T,{MTU3D_HIDDEN_SIZE}], got {tuple(tokens.shape)}"
        )
    if mask.shape != tokens.shape[:2]:
        raise ValueError("point_token_mask does not align with point_tokens")
    if locs.shape != tokens.shape[:2] + (3,):
        raise ValueError("point_token_locs must be agent-frame metric XYZ [B,T,3]")
    data_dict["ptv3_tokens"] = tokens
    data_dict["ptv3_token_mask"] = mask.bool()
    data_dict["ptv3_token_locs"] = locs
    return data_dict


class SpatialPointResidualAdapter(nn.Module):
    """Explicitly bind PTv3 tokens to MTU3D navigation candidates.

    Appending point tokens to the pretrained visual memory leaves it to a
    frozen transformer to discover a new spatial correspondence.  This small
    trainable adapter makes that correspondence explicit: every object or
    frontier candidate receives a distance-weighted local point descriptor,
    while the decision head sees separate object/frontier summaries.  The
    pretrained MTU3D logits are included as prompt-conditioned context, so the
    residual remains instruction dependent even though a scene point cache is
    shared across decisions.
    """

    def __init__(
        self,
        *,
        hidden_size: int = MTU3D_HIDDEN_SIZE,
        bottleneck_size: int = 128,
        initial_radius_m: float = 1.0,
        local_decision_only: bool = False,
    ) -> None:
        super().__init__()
        if initial_radius_m <= 0:
            raise ValueError("initial_radius_m must be positive")
        self.log_radius_m = nn.Parameter(
            torch.tensor(float(initial_radius_m)).log()
        )
        self.token_value = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
        )
        self.query_value = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
        )
        # The residual output layers below are zero-initialized, so enabling
        # semantic attention here still preserves the exact baseline output at
        # step zero.  Starting at one avoids starving the semantic key/query
        # path of gradients during the first optimization steps.
        self.semantic_attention_scale = nn.Parameter(torch.ones(()))
        self.local_decision_only = bool(local_decision_only)
        self.ground_head = nn.Sequential(
            nn.Linear(bottleneck_size * 2 + 7, bottleneck_size, bias=False),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1, bias=False),
        )
        self.decision_head = nn.Sequential(
            nn.Linear(
                bottleneck_size * (4 if self.local_decision_only else 6) + 4,
                bottleneck_size,
                bias=False,
            ),
            nn.GELU(),
            nn.Linear(bottleneck_size, 2, bias=False),
        )
        # Preserve the pre-existing fusion function at initialization.  The
        # output layers receive gradients immediately; earlier layers begin to
        # learn once a non-zero residual is established.
        nn.init.zeros_(self.ground_head[-1].weight)
        nn.init.zeros_(self.decision_head[-1].weight)

    @staticmethod
    def _masked_mean(
        values: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        weight = mask.to(values.dtype).unsqueeze(-1)
        return (values * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _masked_group_statistics(
        logits: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stable log-sum-exp and max for each candidate group."""

        has_value = mask.any(dim=1)
        masked = logits.masked_fill(mask.logical_not(), -1.0e4)
        log_mass = torch.logsumexp(masked, dim=1)
        maximum = masked.amax(dim=1)
        fallback = logits.new_full(log_mass.shape, -20.0)
        return (
            torch.where(has_value, log_mass, fallback),
            torch.where(has_value, maximum, fallback),
        )

    def forward(
        self,
        *,
        point_tokens: torch.Tensor,
        point_token_mask: torch.Tensor,
        point_token_locs: torch.Tensor,
        query_locs: torch.Tensor,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        query_features: torch.Tensor,
        baseline_ground_logits: torch.Tensor,
        baseline_decision_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query_locs.ndim != 3 or query_locs.shape[-1] < 3:
            raise ValueError("query_locs must be [B,N,D>=3]")
        if baseline_ground_logits.shape != query_locs.shape[:2]:
            raise ValueError("baseline ground logits do not align with candidates")
        if baseline_decision_logits.shape != (query_locs.shape[0], 2):
            raise ValueError("baseline decision logits must be [B,2]")
        if query_features.shape != query_locs.shape[:2] + (
            self.query_value[1].in_features,
        ):
            raise ValueError("query_features do not align with candidates")
        # MTU3D/HM3D batches may use non-finite sentinels in padded candidate
        # locations.  Multiplying a derived NaN by a false mask does not remove
        # it, so sanitize padded rows before any distance or attention math.
        safe_point_tokens = torch.where(
            point_token_mask.unsqueeze(-1),
            point_tokens,
            torch.zeros_like(point_tokens),
        )
        safe_query_features = torch.where(
            query_valid.unsqueeze(-1),
            query_features.detach(),
            torch.zeros_like(query_features),
        )
        safe_point_locs = torch.where(
            point_token_mask.unsqueeze(-1),
            point_token_locs,
            torch.zeros_like(point_token_locs),
        )
        safe_query_locs = torch.where(
            query_valid.unsqueeze(-1),
            query_locs[..., :3],
            torch.zeros_like(query_locs[..., :3]),
        )
        if not torch.isfinite(safe_point_tokens).all():
            raise ValueError("Valid PTv3 point tokens must be finite")
        if not torch.isfinite(safe_query_features).all():
            raise ValueError("Valid MTU3D query features must be finite")
        if not torch.isfinite(safe_point_locs).all():
            raise ValueError("Valid PTv3 point locations must be finite")
        if not torch.isfinite(safe_query_locs).all():
            raise ValueError("Valid MTU3D query locations must be finite")
        token_value = self.token_value(safe_point_tokens)
        query_value = self.query_value(safe_query_features)
        delta = safe_query_locs[:, :, None, :] - safe_point_locs[:, None, :, :]
        distance_sq = delta.float().square().sum(dim=-1)
        radius = self.log_radius_m.exp().clamp(0.1, 10.0)
        attention_logits = -0.5 * distance_sq / radius.square()
        semantic_similarity = torch.einsum(
            "bnh,bth->bnt",
            F.normalize(query_value.float(), dim=-1),
            F.normalize(token_value.float(), dim=-1),
        )
        attention_logits = attention_logits + (
            self.semantic_attention_scale * semantic_similarity
        )
        attention_logits = attention_logits.masked_fill(
            point_token_mask[:, None, :].logical_not(), -1.0e4
        )
        attention = attention_logits.softmax(dim=-1).to(token_value.dtype)
        attention = attention * point_token_mask[:, None, :].to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        local_value = torch.einsum("bnt,bth->bnh", attention, token_value)
        has_point = point_token_mask.any(dim=1, keepdim=True)
        nearest_distance = distance_sq.masked_fill(
            point_token_mask[:, None, :].logical_not(), float("inf")
        ).amin(dim=-1).clamp(1.0e-12, 100.0).sqrt().to(local_value.dtype)
        nearest_distance = torch.where(
            has_point, nearest_distance, torch.zeros_like(nearest_distance)
        )
        coverage = torch.exp(
            -0.5 * nearest_distance.float().square() / radius.float().square()
        ).to(local_value.dtype)
        coverage = coverage * has_point.to(coverage.dtype)
        # A scene-level token must not hallucinate local evidence for a
        # candidate that lies outside the reconstructed surface support.
        # Candidate-conditioned high-resolution tokens preserve detail, while
        # this analytic gate makes the residual decay smoothly to the exact
        # baseline when no nearby reconstructed geometry exists.
        local_value = local_value * coverage.unsqueeze(-1)
        distance = distance_sq.clamp(1.0e-12, 10000.0).sqrt().to(
            local_value.dtype
        )
        local_offset = torch.einsum(
            "bnt,bntd->bnd", attention, delta.to(attention.dtype)
        ) / radius.to(attention.dtype)
        local_distance_mean = torch.einsum("bnt,bnt->bn", attention, distance)
        local_distance_second = torch.einsum(
            "bnt,bnt->bn", attention, distance.square()
        )
        local_distance_std = (
            local_distance_second - local_distance_mean.square()
        ).clamp_min(1.0e-8).sqrt()
        local_query_interaction = local_value * query_value
        ground_input = torch.cat(
            (
                local_value,
                local_query_interaction,
                local_offset.to(local_value.dtype),
                nearest_distance.unsqueeze(-1),
                local_distance_mean.unsqueeze(-1),
                local_distance_std.unsqueeze(-1),
                coverage.unsqueeze(-1),
            ),
            dim=-1,
        )
        ground_residual = self.ground_head(ground_input).squeeze(-1)
        ground_residual = ground_residual * coverage
        ground_residual = ground_residual * query_valid.to(ground_residual.dtype)

        global_value = self._masked_mean(token_value, point_token_mask)
        object_value = self._masked_mean(
            local_value, query_valid & real_object_mask
        )
        frontier_value = self._masked_mean(
            local_value, query_valid & real_object_mask.logical_not()
        )
        object_interaction = self._masked_mean(
            local_query_interaction, query_valid & real_object_mask
        )
        frontier_interaction = self._masked_mean(
            local_query_interaction,
            query_valid & real_object_mask.logical_not(),
        )
        query_summary = self._masked_mean(query_value, query_valid)
        global_query_interaction = global_value * query_summary
        frontier_mask = query_valid & real_object_mask.logical_not()
        object_mask = query_valid & real_object_mask
        frontier_log_mass, frontier_max = self._masked_group_statistics(
            ground_residual, frontier_mask
        )
        object_log_mass, object_max = self._masked_group_statistics(
            ground_residual, object_mask
        )
        ground_group_features = torch.stack(
            (frontier_log_mass, object_log_mass, frontier_max, object_max), dim=-1
        ).to(global_value.dtype)
        if self.local_decision_only:
            decision_input = torch.cat(
                (
                    object_value,
                    frontier_value,
                    object_interaction,
                    frontier_interaction,
                    ground_group_features,
                ),
                dim=-1,
            )
        else:
            decision_input = torch.cat(
                (
                    global_value,
                    object_value,
                    frontier_value,
                    object_interaction,
                    frontier_interaction,
                    global_query_interaction,
                    ground_group_features,
                ),
                dim=-1,
            )
        decision_residual = self.decision_head(decision_input)
        if self.local_decision_only:
            # Do not allow candidate-count statistics or a scene embedding to
            # create a decision residual when reconstructed geometry has no
            # local support for any valid candidate.
            decision_coverage = coverage.masked_fill(
                query_valid.logical_not(), 0.0
            ).amax(dim=1)
            decision_residual = decision_residual * decision_coverage.unsqueeze(-1)
        return ground_residual, decision_residual


class GlobalPointSemanticAdapter(nn.Module):
    """Explicitly expose global PTv3 scene semantics to frozen MTU3D queries.

    Appending a new memory type to a frozen transformer is deliberately safe,
    but it also asks the frozen attention layers to discover an unseen token
    distribution without updating their weights.  This adapter makes the
    intended Nav3R interaction explicit: instruction-conditioned MTU3D query
    features attend to the whole PTv3 scene token set.  It does not use token
    positions, so its gain represents global scene semantics rather than local
    geometric correspondence.
    """

    def __init__(
        self,
        *,
        hidden_size: int = MTU3D_HIDDEN_SIZE,
        bottleneck_size: int = 128,
        initial_fusion_scale: float = 0.35,
    ) -> None:
        super().__init__()
        if not 0.0 < initial_fusion_scale < 1.0:
            raise ValueError("initial_fusion_scale must be in (0, 1)")
        self.token_value = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
        )
        self.query_value = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_size),
            nn.GELU(),
        )
        self.log_attention_temperature = nn.Parameter(torch.zeros(()))
        self.fusion_gate_logit = nn.Parameter(
            torch.logit(torch.tensor(float(initial_fusion_scale)))
        )
        self.ground_head = nn.Sequential(
            nn.Linear(bottleneck_size * 3 + 3, bottleneck_size, bias=False),
            nn.GELU(),
            nn.Linear(bottleneck_size, 1, bias=False),
        )
        self.decision_head = nn.Sequential(
            nn.Linear(bottleneck_size * 6 + 2, bottleneck_size, bias=False),
            nn.GELU(),
            nn.Linear(bottleneck_size, 2, bias=False),
        )
        nn.init.zeros_(self.ground_head[-1].weight)
        nn.init.zeros_(self.decision_head[-1].weight)

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weight = mask.to(values.dtype).unsqueeze(-1)
        return (values * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

    def forward(
        self,
        *,
        point_tokens: torch.Tensor,
        point_token_mask: torch.Tensor,
        query_features: torch.Tensor,
        query_valid: torch.Tensor,
        real_object_mask: torch.Tensor,
        baseline_ground_logits: torch.Tensor,
        baseline_decision_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if point_tokens.ndim != 3 or point_tokens.shape[-1] != self.token_value[1].in_features:
            raise ValueError("point_tokens do not match the semantic adapter")
        if query_features.ndim != 3 or query_features.shape[-1] != self.query_value[1].in_features:
            raise ValueError("query_features do not match the semantic adapter")
        if baseline_ground_logits.shape != query_features.shape[:2]:
            raise ValueError("baseline ground logits do not align with queries")
        if baseline_decision_logits.shape != (query_features.shape[0], 2):
            raise ValueError("baseline decision logits must be [B,2]")

        token_value = self.token_value(point_tokens)
        query_value = self.query_value(query_features.detach())
        temperature = self.log_attention_temperature.exp().clamp(0.05, 20.0)
        attention_logits = torch.einsum(
            "bnh,bth->bnt",
            F.normalize(query_value.float(), dim=-1),
            F.normalize(token_value.float(), dim=-1),
        ) / temperature
        attention_logits = attention_logits.masked_fill(
            point_token_mask[:, None, :].logical_not(), -1.0e4
        )
        attention = attention_logits.softmax(dim=-1).to(token_value.dtype)
        attention = attention * point_token_mask[:, None, :].to(attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)
        semantic_context = torch.einsum("bnt,bth->bnh", attention, token_value)
        has_point = point_token_mask.any(dim=1, keepdim=True)
        semantic_context = semantic_context * has_point.unsqueeze(-1).to(
            semantic_context.dtype
        )
        interaction = semantic_context * query_value
        ground_input = torch.cat(
            (
                semantic_context,
                query_value,
                interaction,
                baseline_ground_logits.detach().unsqueeze(-1),
                real_object_mask.to(query_value.dtype).unsqueeze(-1),
                query_valid.to(query_value.dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        ground_residual = self.ground_head(ground_input).squeeze(-1)
        ground_residual = ground_residual * query_valid.to(ground_residual.dtype)
        ground_residual = ground_residual * has_point.to(ground_residual.dtype)

        object_mask = query_valid & real_object_mask
        frontier_mask = query_valid & real_object_mask.logical_not()
        global_value = self._masked_mean(token_value, point_token_mask)
        object_context = self._masked_mean(semantic_context, object_mask)
        frontier_context = self._masked_mean(semantic_context, frontier_mask)
        object_query = self._masked_mean(query_value, object_mask)
        frontier_query = self._masked_mean(query_value, frontier_mask)
        query_summary = self._masked_mean(query_value, query_valid)
        decision_input = torch.cat(
            (
                global_value,
                object_context,
                frontier_context,
                object_query,
                frontier_query,
                global_value * query_summary,
                baseline_decision_logits.detach(),
            ),
            dim=-1,
        )
        decision_residual = self.decision_head(decision_input)
        decision_residual = decision_residual * has_point.to(decision_residual.dtype)
        return ground_residual, decision_residual


class FixedLogitCalibrator(nn.Module):
    """Calibrate fused logits without changing candidate or decision argmax."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("enabled", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("ground_temperature", torch.ones(()))
        self.register_buffer("ground_bias", torch.zeros(()))
        self.register_buffer("decision_temperature", torch.ones(()))

    def configure(
        self,
        *,
        enabled: bool,
        ground_temperature: float = 1.0,
        ground_bias: float = 0.0,
        decision_temperature: float = 1.0,
    ) -> None:
        values = torch.tensor(
            [ground_temperature, ground_bias, decision_temperature],
            dtype=torch.float64,
        )
        if not torch.isfinite(values).all():
            raise ValueError("Logit calibration values must be finite")
        if ground_temperature <= 0.0 or decision_temperature <= 0.0:
            raise ValueError("Logit calibration temperatures must be positive")
        self.enabled.fill_(bool(enabled))
        self.ground_temperature.fill_(float(ground_temperature))
        self.ground_bias.fill_(float(ground_bias))
        self.decision_temperature.fill_(float(decision_temperature))

    def report(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled.item()),
            "ground_temperature": float(self.ground_temperature.item()),
            "ground_bias": float(self.ground_bias.item()),
            "decision_temperature": float(self.decision_temperature.item()),
            "argmax_preserving": True,
        }

    def ground(self, logits: torch.Tensor) -> torch.Tensor:
        if not bool(self.enabled.item()):
            return logits
        return (logits + self.ground_bias.to(logits)) / self.ground_temperature.to(
            logits
        )

    def decision(self, logits: torch.Tensor) -> torch.Tensor:
        if not bool(self.enabled.item()):
            return logits
        return logits / self.decision_temperature.to(logits)


def load_original_mtu3d_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    *,
    allowed_missing_keys: Iterable[str] = (),
) -> Dict[str, Any]:
    """Load the original checkpoint and fail on any old-model incompatibility.

    PTv3 lives in the outer wrapper, so a patched Query3DVLE must still consume
    every original checkpoint tensor with no missing or unexpected keys.
    """

    payload = torch.load(
        str(Path(checkpoint_path).expanduser()), map_location="cpu", weights_only=True
    )
    if not isinstance(payload, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(payload).__name__}")
    for container in ("model_state_dict", "state_dict", "model", "module"):
        candidate = payload.get(container)
        if isinstance(candidate, dict) and candidate:
            payload = candidate
            break
    incompatible = model.load_state_dict(payload, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    allowed_missing = sorted(set(allowed_missing_keys))
    disallowed_missing = sorted(set(missing) - set(allowed_missing))
    unused_allowance = sorted(set(allowed_missing) - set(missing))
    if disallowed_missing or unexpected or unused_allowance:
        raise RuntimeError(
            "Original MTU3D checkpoint is not strictly compatible with the "
            "navigation model: "
            f"missing={missing}, allowed_missing={allowed_missing}, "
            f"disallowed_missing={disallowed_missing}, "
            f"unused_allowance={unused_allowance}, unexpected={unexpected}"
        )
    return {
        "loaded_tensor_count": len(payload),
        "missing_keys": missing,
        "allowed_missing_keys": allowed_missing,
        "disallowed_missing_keys": disallowed_missing,
        "unused_allowed_missing_keys": unused_allowance,
        "unexpected_keys": unexpected,
        "strict_original_coverage": not missing,
        "strict_text_goal_coverage": not disallowed_missing and not unexpected,
    }


class MTU3DPTV3System(nn.Module):
    """Run baseline and point-fused Query3DVLE with a safe learned output gate.

    Appending even zero-valued tokens changes attention normalization.  Blending
    the two complete branches makes fusion scale zero mathematically identical
    to the original model, while retaining gradients for the new adapter.
    """

    BLENDED_LOGIT_KEYS = (
        "ground_logits",
        "og3d_logits",
        "decision_logits",
        "query_cls_logits",
    )

    def __init__(
        self,
        point_encoder: PTV3TokenEncoder,
        navigation_model: nn.Module,
        *,
        enable_spatial_residual: bool = False,
        enable_global_semantic_residual: bool = False,
        append_point_tokens: bool = True,
        point_decision_residual_enabled: bool = True,
        global_semantic_decision_residual_enabled: bool = True,
        require_aligned_spatial_query_locs: bool = False,
        local_spatial_decision_only: bool = False,
        global_semantic_bottleneck_size: int = 128,
        initial_residual_fusion_scale: float = 0.35,
    ):
        super().__init__()
        self.point_encoder = point_encoder
        self.navigation_model = navigation_model
        self.logit_calibrator = FixedLogitCalibrator()
        self.append_point_tokens = bool(append_point_tokens)
        self.point_decision_residual_enabled = bool(
            point_decision_residual_enabled
        )
        self.global_semantic_decision_residual_enabled = bool(
            global_semantic_decision_residual_enabled
        )
        self.require_aligned_spatial_query_locs = bool(
            require_aligned_spatial_query_locs
        )
        self.global_semantic_residual = (
            GlobalPointSemanticAdapter(
                bottleneck_size=global_semantic_bottleneck_size,
                initial_fusion_scale=initial_residual_fusion_scale
            )
            if enable_global_semantic_residual
            else None
        )
        self.spatial_residual = (
            SpatialPointResidualAdapter(
                local_decision_only=local_spatial_decision_only
            )
            if enable_spatial_residual
            else None
        )
        self.spatial_fusion_gate_logit = (
            nn.Parameter(
                torch.logit(torch.tensor(float(initial_residual_fusion_scale)))
            )
            if enable_spatial_residual and enable_global_semantic_residual
            else None
        )
        if local_spatial_decision_only and self.spatial_residual is None:
            raise ValueError(
                "Local spatial decision mode requires the spatial residual path."
            )
        if (
            not self.append_point_tokens
            and self.spatial_residual is None
            and self.global_semantic_residual is None
        ):
            raise ValueError(
                "Disabling point-memory append requires the spatial residual "
                "path; otherwise the fused branch has no point-conditioned signal."
            )

    def forward(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        ptv3_input: Mapping[str, torch.Tensor],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        point_output = self.point_encoder(ptv3_input)
        return self._forward_with_point_output(
            data_dict, point_output, baseline_output=baseline_output
        )

    def forward_from_point_cache(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_cache: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run fusion from a precomputed frozen-Sonata scene representation."""

        point_output = self.point_encoder.project_backbone_cache(point_cache)
        return self._forward_with_point_output(
            data_dict, point_output, baseline_output=baseline_output
        )

    def _forward_with_point_output(
        self,
        data_dict: MutableMapping[str, torch.Tensor],
        point_output: Mapping[str, Any],
        *,
        baseline_output: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        baseline_batch = dict(data_dict)
        fused_batch = dict(data_dict)
        if baseline_output is None:
            baseline_output = self.navigation_model(baseline_batch)
        if self.append_point_tokens:
            add_ptv3_tokens_to_mtu3d_batch(fused_batch, point_output)
            output = self.navigation_model(fused_batch)
        else:
            # Candidate-local PTv3 evidence can be evaluated without changing
            # MTU3D's visual-memory attention normalization.  This isolates the
            # high-resolution spatial residual from the low-resolution appended
            # token branch, which can otherwise inject scene-level noise.
            output = dict(baseline_output)
        semantic_residuals: dict[str, torch.Tensor] = {}
        if self.global_semantic_residual is not None:
            required = ("query_pad_masks", "real_obj_pad_masks")
            missing = [key for key in required if key not in fused_batch]
            if missing:
                raise KeyError(
                    f"Global semantic residual requires MTU3D fields: {missing}"
                )
            semantic_ground, semantic_decision = self.global_semantic_residual(
                point_tokens=point_output["point_tokens"],
                point_token_mask=point_output["point_token_mask"],
                query_features=baseline_output["mtu3d_query_features"],
                query_valid=fused_batch["query_pad_masks"].bool(),
                real_object_mask=fused_batch["real_obj_pad_masks"].bool(),
                baseline_ground_logits=baseline_output["ground_logits"],
                baseline_decision_logits=baseline_output["decision_logits"],
            )
            semantic_residuals = {
                "ground_logits": semantic_ground,
                "og3d_logits": semantic_ground,
            }
            if self.global_semantic_decision_residual_enabled:
                semantic_residuals["decision_logits"] = semantic_decision
            output["ptv3_semantic_ground_residual"] = semantic_ground
            output["ptv3_semantic_decision_residual"] = semantic_decision

        spatial_residuals: dict[str, torch.Tensor] = {}
        if self.spatial_residual is not None:
            required = (
                "query_locs",
                "query_pad_masks",
                "real_obj_pad_masks",
            )
            if self.require_aligned_spatial_query_locs:
                required = (*required, "ptv3_query_locs")
            missing = [key for key in required if key not in fused_batch]
            if missing:
                raise KeyError(
                    f"Spatial point residual requires MTU3D fields: {missing}"
                )
            ground_residual, decision_residual = self.spatial_residual(
                point_tokens=point_output["spatial_point_tokens"],
                point_token_mask=point_output["spatial_point_token_mask"],
                point_token_locs=point_output["spatial_point_token_locs"],
                query_locs=fused_batch.get(
                    "ptv3_query_locs", fused_batch["query_locs"]
                ),
                query_valid=fused_batch["query_pad_masks"].bool(),
                real_object_mask=fused_batch["real_obj_pad_masks"].bool(),
                query_features=baseline_output["mtu3d_query_features"],
                baseline_ground_logits=baseline_output["ground_logits"],
                baseline_decision_logits=baseline_output["decision_logits"],
            )
            if output["ground_logits"].shape != ground_residual.shape:
                raise ValueError("Spatial residual does not align with ground logits")
            spatial_residuals = {
                "ground_logits": ground_residual,
                "og3d_logits": ground_residual,
                "decision_logits": decision_residual,
            }
            output["ptv3_spatial_ground_residual"] = ground_residual
            output["ptv3_spatial_decision_residual"] = decision_residual
        fusion_scale = point_output["fusion_scale"].to(
            device=point_output["point_tokens"].device,
            dtype=point_output["point_tokens"].dtype,
        )
        semantic_scale = (
            torch.sigmoid(self.global_semantic_residual.fusion_gate_logit).to(
                device=fusion_scale.device, dtype=fusion_scale.dtype
            )
            if self.global_semantic_residual is not None
            else None
        )
        spatial_scale = (
            torch.sigmoid(self.spatial_fusion_gate_logit).to(
                device=fusion_scale.device, dtype=fusion_scale.dtype
            )
            if self.spatial_fusion_gate_logit is not None
            else fusion_scale
        )
        for key in self.BLENDED_LOGIT_KEYS:
            if key in output and key in baseline_output:
                if key == "decision_logits" and not self.point_decision_residual_enabled:
                    # A scene-semantic point path is useful for candidate grounding,
                    # but must not perturb MTU3D's already-strong stop/explore head
                    # when the delivery configuration is explicitly ground-only.
                    # Keep this branch exactly equal to the frozen baseline; the
                    # argmax-preserving calibrator below may still calibrate its
                    # confidence without changing the decision.
                    output["ptv3_raw_decision_logits"] = baseline_output[key]
                    output[key] = baseline_output[key]
                    continue
                # Preserve the unblended point-conditioned branch.  Training can
                # supervise this branch directly so a conservative safety gate
                # does not attenuate every adapter gradient.  The public logits
                # remain the safely interpolated outputs used at inference.
                raw_delta = output[key] - baseline_output[key]
                if key in semantic_residuals:
                    raw_delta = raw_delta + semantic_residuals[key]
                if key in spatial_residuals:
                    raw_delta = raw_delta + spatial_residuals[key]
                output[f"ptv3_raw_{key}"] = baseline_output[key] + raw_delta
                blended = baseline_output[key] + fusion_scale * (
                    output[key] - baseline_output[key]
                )
                if key in semantic_residuals:
                    blended = blended + semantic_scale * semantic_residuals[key]
                if key in spatial_residuals:
                    blended = blended + spatial_scale * spatial_residuals[key]
                output[key] = blended
        output["ptv3_tokens"] = point_output["point_tokens"]
        output["ptv3_token_mask"] = point_output["point_token_mask"]
        output["ptv3_token_locs"] = point_output["point_token_locs"]
        output["ptv3_encoded_point_count"] = point_output["encoded_point_count"]
        output["ptv3_hierarchy_levels_restored"] = point_output[
            "hierarchy_levels_restored"
        ]
        output["ptv3_backbone_feature_dim"] = point_output[
            "backbone_feature_dim"
        ]
        output["ptv3_fusion_scale"] = point_output["fusion_scale"]
        output["ptv3_semantic_fusion_scale"] = semantic_scale
        output["ptv3_spatial_fusion_scale"] = spatial_scale
        output["ptv3_point_memory_append_enabled"] = self.append_point_tokens
        output["ptv3_point_decision_residual_enabled"] = (
            self.point_decision_residual_enabled
        )
        output["ptv3_global_semantic_decision_residual_enabled"] = (
            self.global_semantic_decision_residual_enabled
        )
        output["ptv3_spatial_query_locs_source"] = (
            "explicit_aligned_ptv3_query_locs"
            if "ptv3_query_locs" in fused_batch
            else "shared_mtu3d_query_locs"
        )
        output["ptv3_gate_mode"] = (
            "independent_global_semantic_spatial_residual_gates"
            if self.global_semantic_residual is not None
            else "baseline_fused_logit_interpolation"
        )
        for key in ("ground_logits", "og3d_logits"):
            if key in output:
                output[key] = self.logit_calibrator.ground(output[key])
        if "decision_logits" in output:
            output["decision_logits"] = self.logit_calibrator.decision(
                output["decision_logits"]
            )
        output["ptv3_logit_calibration_enabled"] = self.logit_calibrator.enabled
        return output

    def configure_logit_calibration(
        self,
        *,
        enabled: bool,
        ground_temperature: float = 1.0,
        ground_bias: float = 0.0,
        decision_temperature: float = 1.0,
    ) -> None:
        self.logit_calibrator.configure(
            enabled=enabled,
            ground_temperature=ground_temperature,
            ground_bias=ground_bias,
            decision_temperature=decision_temperature,
        )


def configure_frozen_adapter_training(
    system: MTU3DPTV3System,
) -> Dict[str, Any]:
    """Freeze both pretrained backbones and expose only new bridge parameters."""

    for parameter in system.parameters():
        parameter.requires_grad = False
    trainable_modules = (
        system.point_encoder.projector,
        system.point_encoder.confidence_projector,
        system.point_encoder.agent_coord_projector,
    )
    for module in trainable_modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
    if system.spatial_residual is not None:
        for parameter in system.spatial_residual.parameters():
            parameter.requires_grad = True
    if system.global_semantic_residual is not None:
        for parameter in system.global_semantic_residual.parameters():
            parameter.requires_grad = True
    if system.spatial_fusion_gate_logit is not None:
        system.spatial_fusion_gate_logit.requires_grad = True
    system.point_encoder.fusion_gate_logit.requires_grad = True
    trainable_names = [
        name for name, parameter in system.named_parameters() if parameter.requires_grad
    ]
    frozen_names = [
        name for name, parameter in system.named_parameters() if not parameter.requires_grad
    ]
    return {
        "policy": "frozen_sonata_and_mtu3d_train_new_bridge_only",
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if parameter.requires_grad
        ),
        "frozen_parameter_count": sum(
            parameter.numel()
            for parameter in system.parameters()
            if not parameter.requires_grad
        ),
        "trainable_names": trainable_names,
        "frozen_names": frozen_names,
    }


def adapter_optimizer_groups(
    system: MTU3DPTV3System,
    *,
    adapter_lr: float = 1.0e-4,
    gate_lr: float = 1.0e-3,
) -> list[Dict[str, Any]]:
    """Return explicit AdamW groups after frozen-adapter configuration."""

    if adapter_lr <= 0 or gate_lr <= 0:
        raise ValueError("adapter_lr and gate_lr must be positive")
    gates = [system.point_encoder.fusion_gate_logit]
    if system.global_semantic_residual is not None:
        gates.append(system.global_semantic_residual.fusion_gate_logit)
    if system.spatial_fusion_gate_logit is not None:
        gates.append(system.spatial_fusion_gate_logit)
    gate_names = {
        "point_encoder.fusion_gate_logit",
        "global_semantic_residual.fusion_gate_logit",
        "spatial_fusion_gate_logit",
    }
    adapter_parameters = [
        parameter
        for name, parameter in system.named_parameters()
        if parameter.requires_grad and name not in gate_names
    ]
    if not all(gate.requires_grad for gate in gates) or not adapter_parameters:
        raise RuntimeError("Call configure_frozen_adapter_training before optimizer setup")
    return [
        {"params": adapter_parameters, "lr": float(adapter_lr), "name": "adapter"},
        {"params": gates, "lr": float(gate_lr), "name": "fusion_gate"},
    ]
