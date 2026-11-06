"""Candidate-local binding for high-resolution frozen PTv3 features.

The production Sonata encoder restores features to its input voxel scale.  A
global fixed-token mean pool discards small-object detail, while global
candidate-to-point attention is unnecessarily expensive.  This module binds a
fixed, deterministic set of nearby restored features to each MTU3D candidate
before any trainable fusion is applied.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


# Disjoint metric shells.  Near evidence gets most of the 64-token budget,
# while two wider rings retain room/layout context for frontier candidates.
DEFAULT_LOCAL_SHELLS: tuple[tuple[float, float, int], ...] = (
    (0.0, 0.5, 32),
    (0.5, 1.5, 20),
    (1.5, 3.0, 12),
)


def attach_same_source_segment_semantics(
    local: dict[str, Any],
    data_dict: Mapping[str, Any],
    *,
    maximum_center_distance_m: float = 1.0,
    box_margin_m: float = 0.25,
) -> dict[str, Any]:
    """Lift frozen MTU3D RGB segment features onto local ZPlusM/PTv3 points.

    The segment locations and DINO features are produced from the same causal
    RGB observations as the current MTU3D decision.  They carry no goal
    coordinates or teacher labels.  Each local point receives the nearest
    valid segment feature only when it lies inside the segment box (plus a
    fixed margin) or within a fixed metric radius of its center.
    """

    keys = (
        "ptv3_segment_locs",
        "ptv3_segment_semantic_features",
        "ptv3_segment_valid",
    )
    present = [key in data_dict for key in keys]
    if not any(present):
        return local
    if not all(present):
        missing = [key for key, exists in zip(keys, present) if not exists]
        raise KeyError(f"incomplete same-source segment semantics: {missing}")
    if maximum_center_distance_m <= 0 or box_margin_m < 0:
        raise ValueError("semantic lifting distance must be positive and margin non-negative")

    point_locs = local["local_point_locs"]
    point_valid = local["local_point_mask"].bool()
    segment_locs = torch.as_tensor(
        data_dict["ptv3_segment_locs"],
        device=point_locs.device,
        dtype=point_locs.dtype,
    )
    # In MTU3D online inference these are the frozen 768-D accumulated
    # stage-1 object/segment embeddings.  Their raw RGB DINOv2 precursor is
    # 1024-D, but the stage-2 ``mv_encoder`` contract is 768-D.
    segment_features = torch.as_tensor(
        data_dict["ptv3_segment_semantic_features"],
        device=point_locs.device,
    )
    segment_valid = torch.as_tensor(
        data_dict["ptv3_segment_valid"],
        device=point_locs.device,
        dtype=torch.bool,
    )
    if segment_locs.ndim != 3 or segment_locs.shape[-1] < 3:
        raise ValueError("segment locations must be [B,S,>=3]")
    if segment_features.ndim != 3 or segment_features.shape[:2] != segment_locs.shape[:2]:
        raise ValueError("segment semantic features must be [B,S,D]")
    if segment_valid.shape != segment_locs.shape[:2]:
        raise ValueError("segment-valid mask must be [B,S]")
    if segment_locs.shape[0] != point_locs.shape[0]:
        raise ValueError("segment and local-point batch sizes differ")

    semantics = segment_features.new_zeros(
        (*point_locs.shape[:3], segment_features.shape[-1])
    )
    semantic_valid = torch.zeros_like(point_valid)
    nearest_distance = point_locs.new_zeros(point_valid.shape)
    for batch_index in range(point_locs.shape[0]):
        valid_indices = segment_valid[batch_index].nonzero().flatten()
        if not len(valid_indices):
            continue
        centers = segment_locs[batch_index, valid_indices, :3].float()
        features = segment_features[batch_index, valid_indices]
        flat_points = point_locs[batch_index].reshape(-1, 3).float()
        flat_valid = point_valid[batch_index].reshape(-1)
        distances = torch.cdist(flat_points, centers)
        best_distance, best_local_index = distances.min(dim=-1)
        accepted = flat_valid & (best_distance <= float(maximum_center_distance_m))
        if segment_locs.shape[-1] >= 6:
            sizes = segment_locs[batch_index, valid_indices, 3:6].float().abs()
            selected_centers = centers[best_local_index]
            selected_half_sizes = sizes[best_local_index] * 0.5 + float(box_margin_m)
            inside = (
                (flat_points - selected_centers).abs() <= selected_half_sizes
            ).all(dim=-1)
            accepted |= flat_valid & inside
        flat_semantics = semantics[batch_index].reshape(
            -1, segment_features.shape[-1]
        )
        flat_semantics[accepted] = features[best_local_index[accepted]]
        semantic_valid[batch_index].reshape(-1)[accepted] = True
        nearest_distance[batch_index].reshape(-1)[accepted] = best_distance[
            accepted
        ].to(nearest_distance.dtype)
    local["local_semantic_features"] = semantics
    local["local_semantic_mask"] = semantic_valid
    local["local_semantic_nearest_segment_distance_m"] = nearest_distance
    local["local_semantic_coverage"] = (
        (semantic_valid & point_valid).sum(dim=-1).float()
        / point_valid.sum(dim=-1).clamp_min(1).float()
    )
    local["same_source_semantic_lifting"] = (
        "nearest_frozen_mtu3d_rgb_segment_in_candidate_local_metric_frame"
    )
    return local


def _validate_shells(
    shells: Sequence[tuple[float, float, int]],
) -> tuple[tuple[float, float, int], ...]:
    normalized = tuple(
        (float(lower), float(upper), int(capacity))
        for lower, upper, capacity in shells
    )
    if not normalized:
        raise ValueError("At least one candidate-local shell is required")
    previous_upper = 0.0
    for index, (lower, upper, capacity) in enumerate(normalized):
        if lower < 0 or upper <= lower or capacity < 1:
            raise ValueError(f"Invalid local shell {normalized[index]}")
        if index == 0 and lower != 0.0:
            raise ValueError("The first local shell must start at zero metres")
        if index and lower != previous_upper:
            raise ValueError("Candidate-local shells must be contiguous")
        previous_upper = upper
    return normalized


def bind_highres_ptv3_to_candidates(
    cache: Mapping[str, Any],
    *,
    query_locs: torch.Tensor,
    query_valid: torch.Tensor,
    shells: Sequence[tuple[float, float, int]] = DEFAULT_LOCAL_SHELLS,
    query_chunk_size: int = 32,
) -> dict[str, Any]:
    """Gather deterministic multi-shell PTv3 evidence for every candidate.

    Args:
        cache: Output of ``PTV3TokenEncoder.encode_frozen_backbone`` with
            ``retain_high_resolution_cache=True``.
        query_locs: Agent-frame metric candidate locations ``[B,Q,>=3]``.
        query_valid: Valid-candidate mask ``[B,Q]`` (``True`` means real).
        shells: Contiguous ``(lower_m, upper_m, capacity)`` specifications.
        query_chunk_size: Bounds the temporary ``cdist`` matrix.

    Returns:
        Candidate-major tensors ``[B,Q,64,...]`` under ``local_*`` keys.  Empty
        or padded candidates remain exactly zero with an all-false mask.
    """

    required = {
        "highres_backbone_features",
        "highres_point_batch",
        "highres_point_locs",
    }
    missing = sorted(required.difference(cache))
    if missing:
        raise KeyError(f"High-resolution PTv3 cache lacks fields: {missing}")
    normalized_shells = _validate_shells(shells)
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")
    if query_locs.ndim != 3 or query_locs.shape[-1] < 3:
        raise ValueError(f"query_locs must be [B,Q,>=3], got {query_locs.shape}")
    if query_valid.shape != query_locs.shape[:2]:
        raise ValueError(
            f"query_valid must be {query_locs.shape[:2]}, got {query_valid.shape}"
        )

    features = cache["highres_backbone_features"]
    point_batch = cache["highres_point_batch"]
    point_locs = cache["highres_point_locs"]
    if features.ndim != 2:
        raise ValueError(f"High-resolution features must be [N,C], got {features.shape}")
    if point_locs.shape != (len(features), 3):
        raise ValueError("High-resolution feature/location shapes do not agree")
    if point_batch.shape != (len(features),):
        raise ValueError("High-resolution point batch must be [N]")
    if query_locs.device != features.device or point_locs.device != features.device:
        raise ValueError("Queries and high-resolution PTv3 cache must share a device")

    batch_size, query_count = query_locs.shape[:2]
    if point_batch.numel() and int(point_batch.max().item()) >= batch_size:
        raise ValueError("High-resolution cache contains an unknown batch index")
    local_capacity = sum(capacity for _, _, capacity in normalized_shells)
    local_features = features.new_zeros(
        (batch_size, query_count, local_capacity, features.shape[-1])
    )
    local_locs = point_locs.new_zeros(
        (batch_size, query_count, local_capacity, 3)
    )
    local_distance = point_locs.new_zeros(
        (batch_size, query_count, local_capacity)
    )
    local_mask = torch.zeros(
        (batch_size, query_count, local_capacity),
        dtype=torch.bool,
        device=features.device,
    )
    local_shell_index = torch.full(
        (batch_size, query_count, local_capacity),
        fill_value=-1,
        dtype=torch.int8,
        device=features.device,
    )

    optional_fields = {
        "highres_confidence": "local_confidence",
        "highres_semantic_features": "local_semantic_features",
        "highres_observation_count": "local_observation_count",
        "highres_age": "local_age",
    }
    optional_outputs: dict[str, torch.Tensor] = {}
    for source, destination in optional_fields.items():
        value = cache.get(source)
        if value is None:
            continue
        if value.shape[0] != len(features):
            raise ValueError(f"{source} is not aligned with high-resolution points")
        optional_outputs[destination] = value.new_zeros(
            (batch_size, query_count, local_capacity, *value.shape[1:])
        )

    query_xyz = torch.nan_to_num(query_locs[..., :3].float())
    query_valid = query_valid.bool()
    for batch_index in range(batch_size):
        members = point_batch == batch_index
        batch_features = features[members]
        batch_locs = point_locs[members]
        if not len(batch_features):
            continue
        finite_points = torch.isfinite(batch_locs).all(dim=-1)
        finite_points &= torch.isfinite(batch_features.float()).all(dim=-1)
        batch_features = batch_features[finite_points]
        batch_locs = batch_locs[finite_points]
        if not len(batch_features):
            continue
        batch_optional = {
            destination: cache[source][members][finite_points]
            for source, destination in optional_fields.items()
            if destination in optional_outputs
        }
        for query_start in range(0, query_count, int(query_chunk_size)):
            query_end = min(query_start + int(query_chunk_size), query_count)
            chunk_query = query_xyz[batch_index, query_start:query_end]
            chunk_valid = query_valid[batch_index, query_start:query_end]
            distances = torch.cdist(chunk_query, batch_locs.float())
            output_start = 0
            for shell_index, (lower, upper, capacity) in enumerate(
                normalized_shells
            ):
                output_end = output_start + capacity
                shell_valid = distances <= upper
                if lower > 0:
                    shell_valid &= distances > lower
                shell_valid &= chunk_valid[:, None]
                ranked = distances.masked_fill(~shell_valid, float("inf"))
                selected_count = min(capacity, ranked.shape[1])
                if selected_count:
                    selected_distance, selected_index = torch.topk(
                        ranked, k=selected_count, dim=1, largest=False
                    )
                    selected_valid = torch.isfinite(selected_distance)
                    destination = slice(output_start, output_start + selected_count)
                    gathered_features = batch_features[selected_index]
                    gathered_locs = batch_locs[selected_index]
                    local_features[
                        batch_index, query_start:query_end, destination
                    ] = gathered_features * selected_valid.unsqueeze(-1).to(
                        gathered_features.dtype
                    )
                    local_locs[
                        batch_index, query_start:query_end, destination
                    ] = gathered_locs * selected_valid.unsqueeze(-1).to(
                        gathered_locs.dtype
                    )
                    local_distance[
                        batch_index, query_start:query_end, destination
                    ] = torch.where(
                        selected_valid,
                        selected_distance.to(local_distance.dtype),
                        torch.zeros_like(selected_distance, dtype=local_distance.dtype),
                    )
                    local_mask[
                        batch_index, query_start:query_end, destination
                    ] = selected_valid
                    local_shell_index[
                        batch_index, query_start:query_end, destination
                    ] = torch.where(
                        selected_valid,
                        torch.full_like(
                            selected_index, shell_index, dtype=torch.int8
                        ),
                        torch.full_like(selected_index, -1, dtype=torch.int8),
                    )
                    for destination_name, value in batch_optional.items():
                        gathered = value[selected_index]
                        mask_shape = (*selected_valid.shape, *([1] * (gathered.ndim - 2)))
                        optional_outputs[destination_name][
                            batch_index, query_start:query_end, destination
                        ] = gathered * selected_valid.reshape(mask_shape).to(
                            gathered.dtype
                        )
                output_start = output_end

    shell_counts = torch.stack(
        [
            ((local_shell_index == index) & local_mask).sum(dim=-1)
            for index in range(len(normalized_shells))
        ],
        dim=-1,
    )
    return {
        "schema": "nav3r-candidate-local-ptv3/v25",
        "local_backbone_features": local_features,
        "local_point_locs": local_locs,
        "local_point_distance": local_distance,
        "local_point_mask": local_mask,
        "local_shell_index": local_shell_index,
        "local_shell_counts": shell_counts,
        "local_has_evidence": local_mask.any(dim=-1),
        "local_shells_m": [list(shell) for shell in normalized_shells],
        **optional_outputs,
    }
