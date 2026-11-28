from __future__ import annotations

import torch
import pytest
from torch import nn

pytest.importorskip("huggingface_hub")

from stream3r.models.stream3r import STream3R


def _tiny_stream3r() -> STream3R:
    model = STream3R.__new__(STream3R)
    nn.Module.__init__(model)

    aggregator = nn.Module()
    aggregator.patch_embed = nn.Linear(2, 2)
    aggregator.hint_patch_embed = nn.Linear(2, 2)
    aggregator.hint_norm = nn.LayerNorm(2)
    aggregator.hint_gate = nn.Parameter(torch.zeros(()))
    aggregator.hint_local_gate = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    model.aggregator = aggregator
    model.camera_head = nn.Linear(2, 2)
    model.point_head = nn.Linear(2, 2)
    model.depth_head = nn.Linear(2, 2)
    return model


def _trainable_names(model: STream3R) -> set[str]:
    return {name for name, parameter in model.named_parameters() if parameter.requires_grad}


def test_backbone_mode_trains_only_hint_path() -> None:
    model = _tiny_stream3r()
    model.set_freeze("backbone")

    trainable = _trainable_names(model)
    assert trainable
    assert all(name.startswith("aggregator.hint_") for name in trainable)
    assert not any(name.startswith("camera_head.") for name in trainable)
    assert not any(name.startswith("depth_head.") for name in trainable)


def test_hint_camera_depth_mode_adds_only_relevant_heads() -> None:
    model = _tiny_stream3r()
    model.set_freeze("hint_camera_depth")

    trainable = _trainable_names(model)
    assert any(name.startswith("aggregator.hint_") for name in trainable)
    assert any(name.startswith("camera_head.") for name in trainable)
    assert any(name.startswith("depth_head.") for name in trainable)
    assert not any(name.startswith("point_head.") for name in trainable)
    assert not any(name.startswith("aggregator.patch_embed.") for name in trainable)


def test_hint_depth_mode_keeps_camera_head_frozen() -> None:
    model = _tiny_stream3r()
    model.set_freeze("hint_depth")

    trainable = _trainable_names(model)
    assert any(name.startswith("aggregator.hint_") for name in trainable)
    assert any(name.startswith("depth_head.") for name in trainable)
    assert not any(name.startswith("camera_head.") for name in trainable)
    assert not any(name.startswith("point_head.") for name in trainable)


def test_local_hint_gate_mode_trains_only_patchwise_gate() -> None:
    model = _tiny_stream3r()
    model.set_freeze("local_hint_gate")

    trainable = _trainable_names(model)
    assert trainable
    assert all(name.startswith("aggregator.hint_local_gate.") for name in trainable)


def test_global_refinement_mode_keeps_untrained_local_gate_frozen() -> None:
    model = _tiny_stream3r()
    model.set_freeze("hint_camera_depth_no_local")

    trainable = _trainable_names(model)
    assert any(name.startswith("aggregator.hint_patch_embed.") for name in trainable)
    assert any(name.startswith("camera_head.") for name in trainable)
    assert any(name.startswith("depth_head.") for name in trainable)
    assert not any(name.startswith("aggregator.hint_local_gate.") for name in trainable)
