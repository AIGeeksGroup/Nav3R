from __future__ import annotations

import torch

from nav3r.integration.ptv3_causal_controls import make_highres_point_cache_control


def _cache(offset: float = 0.0):
    return {
        "highres_backbone_features": torch.arange(12, dtype=torch.float32).reshape(4, 3) + offset,
        "highres_point_locs": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "highres_point_batch": torch.zeros(4, dtype=torch.long),
        "highres_confidence": torch.arange(4, dtype=torch.float32).reshape(4, 1),
        "highres_semantic_features": torch.arange(8, dtype=torch.float32).reshape(4, 2),
    }


def test_zero_content_preserves_geometry_and_coverage():
    cache = _cache()
    controlled = make_highres_point_cache_control(
        cache, mode="ptv3_zero_content", identity="scene/episode/step", seed=1
    )
    assert torch.equal(controlled["highres_point_locs"], cache["highres_point_locs"])
    assert torch.equal(controlled["highres_point_batch"], cache["highres_point_batch"])
    assert not bool(controlled["highres_backbone_features"].any())
    assert not bool(controlled["highres_semantic_features"].any())


def test_spatial_shuffle_is_deterministic_and_keeps_feature_bundle_together():
    cache = _cache()
    first = make_highres_point_cache_control(
        cache, mode="spatial_feature_shuffle", identity="a", seed=7
    )
    second = make_highres_point_cache_control(
        cache, mode="spatial_feature_shuffle", identity="a", seed=7
    )
    assert torch.equal(first["highres_backbone_features"], second["highres_backbone_features"])
    assert first["control_permutation_sha256"] == second["control_permutation_sha256"]
    assert torch.equal(first["highres_point_locs"], cache["highres_point_locs"])
    assert not torch.equal(first["highres_backbone_features"], cache["highres_backbone_features"])
    # Original row identity is encoded in both feature and confidence values.
    assert torch.equal(
        first["highres_backbone_features"][:, 0] / 3,
        first["highres_confidence"][:, 0],
    )


def test_wrong_scene_is_explicit_and_never_selected_by_metric():
    correct = _cache()
    wrong = _cache(100.0)
    controlled = make_highres_point_cache_control(
        correct,
        mode="wrong_scene",
        identity="fixed-pair-a-to-b",
        seed=2,
        wrong_scene_cache=wrong,
    )
    assert torch.equal(
        controlled["highres_backbone_features"], wrong["highres_backbone_features"]
    )
    audit = controlled["point_cache_control"]
    assert audit["wrong_scene_pair_predeclared"] is True
    assert audit["selection_uses_navigation_metrics"] is False
