from __future__ import annotations

import copy
from unittest.mock import patch

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory_v98 import (
    DualTypeGateObjectAwarePTV3Attention,
    MTU3DPTV3CandidateMemoryV98System,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v77 import (
    ObjectAwareAlignedSemanticShellPTV3Attention,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v77 import (
    _fixture as _v77_fixture,
)
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    zero_ptv3_backbone,
)


def fusion() -> DualTypeGateObjectAwarePTV3Attention:
    torch.manual_seed(98)
    return DualTypeGateObjectAwarePTV3Attention(
        point_feature_dim=12,
        hidden_size=16,
        semantic_feature_dim=16,
        shell_count=3,
        attention_rank=8,
        lora_rank=4,
    )


def memory() -> dict[str, torch.Tensor | str]:
    return {
        "query_is_object": torch.tensor([[True, False, True]]),
        "gate_mode": "public",
    }


def raw_parent(
    _self: torch.nn.Module,
    query: torch.Tensor,
    _memory: dict[str, torch.Tensor | str],
) -> torch.Tensor:
    delta = torch.arange(query.numel(), dtype=query.dtype).reshape_as(query)
    return query + delta + 1.0


def test_v98_zero_gates_are_exact_for_both_candidate_types() -> None:
    model = fusion()
    query = torch.randn(1, 3, 16)
    with patch.object(
        ObjectAwareAlignedSemanticShellPTV3Attention,
        "forward",
        autospec=True,
        side_effect=raw_parent,
    ):
        assert torch.equal(model(query, memory()), query)


def test_v98_object_and_frontier_gates_are_independent() -> None:
    model = fusion()
    query = torch.randn(1, 3, 16)
    local = memory()
    with patch.object(
        ObjectAwareAlignedSemanticShellPTV3Attention,
        "forward",
        autospec=True,
        side_effect=raw_parent,
    ):
        raw = copy.deepcopy(local)
        raw["gate_mode"] = "raw"
        raw_delta = model(query, raw) - query

        model.object_gate_raw.data.fill_(0.5)
        public = model(query, local) - query
        scale = torch.tanh(torch.tensor(0.5))
        assert torch.allclose(public[:, [0, 2]], raw_delta[:, [0, 2]] * scale)
        assert torch.equal(public[:, 1], torch.zeros_like(public[:, 1]))

        model.object_gate_raw.data.zero_()
        model.frontier_gate_raw.data.fill_(-0.25)
        public = model(query, local) - query
        frontier_scale = torch.tanh(torch.tensor(-0.25))
        assert torch.equal(public[:, [0, 2]], torch.zeros_like(public[:, [0, 2]]))
        assert torch.allclose(public[:, 1], raw_delta[:, 1] * frontier_scale)


def test_v98_raw_and_off_modes_ignore_public_gate_values() -> None:
    model = fusion()
    model.object_gate_raw.data.fill_(2.0)
    model.frontier_gate_raw.data.fill_(-2.0)
    query = torch.randn(1, 3, 16)
    with patch.object(
        ObjectAwareAlignedSemanticShellPTV3Attention,
        "forward",
        autospec=True,
        side_effect=raw_parent,
    ):
        raw = memory()
        raw["gate_mode"] = "raw"
        assert not torch.equal(model(query, raw), query)
        off = memory()
        off["gate_mode"] = "off"
        assert torch.equal(model(query, off), query)


def test_v98_system_zero_exact_and_has_only_two_public_gate_parameters() -> None:
    old, batch, cache = _v77_fixture()
    system = MTU3DPTV3CandidateMemoryV98System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    report = configure_frozen_candidate_memory_training(system)
    gate_names = sorted(
        name
        for name in report["trainable_names"]
        if name.endswith("gate_raw")
    )
    assert gate_names == [
        "point_memory_adapter.fusion.frontier_gate_raw",
        "point_memory_adapter.fusion.object_gate_raw",
    ]
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(public["ground_logits"], baseline["ground_logits"])
    assert torch.equal(public["decision_logits"], baseline["decision_logits"])

    with torch.no_grad():
        system.point_memory_adapter.fusion.object_gate_raw.fill_(0.5)
        system.point_memory_adapter.fusion.frontier_gate_raw.fill_(-0.5)
    zero = system.forward_public_from_local_memory(
        dict(batch),
        zero_ptv3_backbone(local),
        baseline_output=baseline,
        gate_mode="public",
    )
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])
