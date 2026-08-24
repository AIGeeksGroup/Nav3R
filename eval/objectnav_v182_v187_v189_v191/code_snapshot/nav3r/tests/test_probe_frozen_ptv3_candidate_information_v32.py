from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "probe_frozen_ptv3_candidate_information_v32.py"
)
SPEC = importlib.util.spec_from_file_location("ptv3_information_probe_v32", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_pool_uses_only_ptv3_and_keeps_candidate_axis() -> None:
    features = torch.arange(1 * 3 * 4 * 5, dtype=torch.float32).reshape(1, 3, 4, 5)
    mask = torch.tensor([[[True, True, False, False], [True, True, True, True], [False] * 4]])
    local = {
        "local_backbone_features": features,
        "local_point_mask": mask,
        "query_valid": torch.tensor([[True, True, False]]),
        # Deliberately present but prohibited from the probe pool.
        "local_semantic_features": torch.randn(1, 3, 4, 7),
        "local_point_locs": torch.randn(1, 3, 4, 3),
    }
    pooled, valid = MODULE.pool_ptv3(local)
    assert pooled.shape == (3, 10)
    assert pooled.dtype == torch.float16
    assert torch.equal(valid, torch.tensor([True, True, False]))
    assert torch.count_nonzero(pooled[2]) == 0
    changed = dict(local)
    changed["local_semantic_features"] = local["local_semantic_features"] + 1000
    changed["local_point_locs"] = local["local_point_locs"] + 1000
    second, _ = MODULE.pool_ptv3(changed)
    assert torch.equal(pooled, second)


def test_linear_probe_masks_invalid_candidates() -> None:
    torch.manual_seed(2)
    model = MODULE.CategoryConditionedLinearPTV3Probe(2, 6)
    features = torch.randn(2, 4, 6)
    valid = torch.tensor([[True, True, False, False], [True, False, True, False]])
    logits = model(features, torch.tensor([0, 1]), valid)
    assert torch.isfinite(logits[valid]).all()
    assert (logits[~valid] == torch.finfo(logits.dtype).min).all()


def test_paired_bootstrap_positive_direction_is_correct_points() -> None:
    good = {
        "records": [
            {"identity": f"i{i}", "scene": "a" if i < 2 else "b", "loss": 1.0, "correct": 1}
            for i in range(4)
        ]
    }
    bad = {
        "records": [
            {"identity": f"i{i}", "scene": "a" if i < 2 else "b", "loss": 2.0, "correct": 0}
            for i in range(4)
        ]
    }
    report = MODULE.paired_scene_bootstrap(good, bad, seed=3)
    assert report["loss_margin_positive_means_correct_better"] == 1.0
    assert report["loss_margin_scene_bootstrap_ci95"]["low"] == 1.0
    assert report["top1_gain_positive_means_correct_better"] == 1.0

