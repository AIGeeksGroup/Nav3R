"""Predeclared causal controls for candidate-local reconstructed point memory."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Optional

import torch


ALIGNED_HIGHRES_FIELDS = (
    "highres_backbone_features",
    "highres_point_locs",
    "highres_point_batch",
    "highres_confidence",
    "highres_semantic_features",
    "highres_observation_count",
    "highres_age",
)


def _deterministic_permutation(count: int, *, identity: str, seed: int) -> torch.Tensor:
    digest = hashlib.sha256(f"{identity}\0{int(seed)}".encode("utf-8")).digest()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(digest[:8], "little") % (2**63 - 1))
    return torch.randperm(count, generator=generator)


def make_highres_point_cache_control(
    correct_cache: Mapping[str, Any],
    *,
    mode: str,
    identity: str,
    seed: int,
    wrong_scene_cache: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create a fixed, target-independent point-cache intervention.

    Modes:
      * ``correct``: untouched causal cache;
      * ``ptv3_zero_content``: retain point locations/coverage but zero frozen
        PTv3 and lifted semantic content (a geometry-only control);
      * ``spatial_feature_shuffle``: retain locations but apply one deterministic
        permutation to every aligned feature/quality field;
      * ``wrong_scene``: use a predeclared different-scene cache.  Pairing must
        be fixed before evaluation and cannot depend on navigation outcomes.
    """

    if mode not in {
        "correct",
        "ptv3_zero_content",
        "spatial_feature_shuffle",
        "wrong_scene",
    }:
        raise ValueError(f"Unknown point-cache control mode: {mode}")
    source = correct_cache
    if mode == "wrong_scene":
        if wrong_scene_cache is None:
            raise ValueError("wrong_scene control requires a predeclared paired cache")
        source = wrong_scene_cache
    required = {
        "highres_backbone_features",
        "highres_point_locs",
        "highres_point_batch",
    }
    missing = sorted(required.difference(source))
    if missing:
        raise KeyError(f"Point-cache control source lacks fields: {missing}")
    count = len(source["highres_backbone_features"])
    result = dict(source)
    if mode == "ptv3_zero_content":
        result["highres_backbone_features"] = torch.zeros_like(
            source["highres_backbone_features"]
        )
        if "highres_semantic_features" in source:
            result["highres_semantic_features"] = torch.zeros_like(
                source["highres_semantic_features"]
            )
    elif mode == "spatial_feature_shuffle":
        permutation_cpu = _deterministic_permutation(
            count, identity=identity, seed=seed
        )
        # Geometry and batch membership stay fixed. All other aligned evidence
        # moves together, preserving marginal values without preserving their
        # correspondence to reconstructed locations.
        for key in ALIGNED_HIGHRES_FIELDS:
            if key in {"highres_point_locs", "highres_point_batch"} or key not in source:
                continue
            value = source[key]
            if len(value) != count:
                raise ValueError(f"Aligned control field {key} has the wrong length")
            result[key] = value[permutation_cpu.to(value.device)]
        result["control_permutation_sha256"] = hashlib.sha256(
            permutation_cpu.numpy().tobytes()
        ).hexdigest()
    result["point_cache_control"] = {
        "mode": mode,
        "identity": str(identity),
        "seed": int(seed),
        "uses_target_coordinates": False,
        "selection_uses_navigation_metrics": False,
        "wrong_scene_pair_predeclared": mode == "wrong_scene",
    }
    return result
