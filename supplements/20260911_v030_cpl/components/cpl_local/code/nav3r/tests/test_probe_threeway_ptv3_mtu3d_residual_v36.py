from __future__ import annotations

import torch
import torch.nn.functional as F

from scripts.probe_threeway_ptv3_mtu3d_residual_v36 import (
    CategoryPTV3Residual,
)


def test_v36_zero_initialization_is_exact_frozen_mtu3d_baseline():
    model = CategoryPTV3Residual(2, 4)
    features = torch.randn(2, 3, 4)
    category = torch.tensor([0, 1])
    valid = torch.tensor([[True, True, False], [True, False, False]])
    baseline = torch.randn(2, 3)
    residual = model(features, category, valid)
    assert torch.equal(residual, torch.zeros_like(residual))
    assert torch.equal(baseline + residual, baseline)


def test_v36_teacher_loss_trains_only_point_residual_weight():
    model = CategoryPTV3Residual(2, 4)
    features = torch.tensor(
        [
            [[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0]],
        ]
    )
    category = torch.tensor([0, 1])
    valid = torch.ones(2, 2, dtype=torch.bool)
    baseline = torch.zeros(2, 2)
    target = torch.tensor([0, 0])
    loss = F.cross_entropy(baseline + model(features, category, valid), target)
    loss.backward()
    assert model.weight.weight.grad is not None
    assert torch.count_nonzero(model.weight.weight.grad) > 0


def test_v36_invalid_candidate_residual_is_always_zero_without_bias():
    model = CategoryPTV3Residual(1, 4)
    with torch.no_grad():
        model.weight.weight.fill_(2.0)
    residual = model(
        torch.ones(1, 2, 4),
        torch.tensor([0]),
        torch.tensor([[True, False]]),
    )
    assert residual[0, 0] != 0
    assert residual[0, 1] == 0
