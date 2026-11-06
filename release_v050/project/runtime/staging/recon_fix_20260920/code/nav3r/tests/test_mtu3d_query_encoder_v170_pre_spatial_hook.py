from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn


pytest.importorskip("transformers")

MTU3D_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "MTU3D"
sys.path.insert(0, str(MTU3D_ROOT))

from modules.grounding.query_encoder import QueryEncoderLayer  # noqa: E402


class _RecordSelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: torch.Tensor | None = None

    def forward(self, tgt, **kwargs):
        self.seen = tgt.detach().clone()
        return tgt


class _IdentityFFN(nn.Module):
    def forward(self, tgt):
        return tgt


def test_v170_hook_runs_after_cross_attention_before_spatial_reasoning():
    torch.manual_seed(170)
    hidden = 8
    layer = QueryEncoderLayer(
        d_model=hidden,
        nhead=2,
        memories=["mv", "prompt"],
        dim_feedforward=16,
        dropout=0.0,
        structure="mixed",
    ).eval()

    recorder = _RecordSelfAttention()
    layer.self_attn = recorder
    layer.ffn = _IdentityFFN()

    query = torch.randn(1, 3, hidden)
    input_dict = {
        "query": (
            query,
            torch.zeros(1, 3, dtype=torch.bool),
            torch.zeros(1, 3, hidden),
        ),
        "mv": (
            torch.randn(1, 4, hidden),
            torch.zeros(1, 4, dtype=torch.bool),
            torch.zeros(1, 4, hidden),
        ),
        "prompt": (
            torch.randn(1, 2, hidden),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.zeros(1, 2, hidden),
        ),
    }
    point_memory = {"sentinel": torch.tensor(170)}
    audit: dict[str, object] = {}

    def hook(layer_index, post_cross_attention_query, received_memory):
        audit["layer_index"] = layer_index
        audit["pre_hook"] = post_cross_attention_query.detach().clone()
        audit["same_memory"] = received_memory is point_memory
        return post_cross_attention_query + 0.25

    output = layer(
        query,
        input_dict,
        nav3r_pre_spatial_hook=hook,
        nav3r_layer_index=1,
        nav3r_point_memory=point_memory,
    )

    assert audit["layer_index"] == 1
    assert audit["same_memory"] is True
    assert recorder.seen is not None
    expected = audit["pre_hook"] + 0.25
    assert torch.equal(recorder.seen, expected)
    assert torch.equal(output, expected)

