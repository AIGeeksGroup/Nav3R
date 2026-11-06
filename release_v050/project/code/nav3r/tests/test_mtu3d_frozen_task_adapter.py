from __future__ import annotations

import torch

from nav3r.integration.mtu3d_frozen_task_adapter import (
    FrozenMTU3DDecoupledTaskResidualV123,
    FrozenMTU3DGoalConditionedTaskResidualV132,
    FrozenMTU3DTaskResidual,
    FrozenMTU3DVisualSemanticTaskResidualV134,
)


def test_zero_gate_is_exact_raw_mtu3d_baseline() -> None:
    adapter = FrozenMTU3DTaskResidual(hidden_size=8, rank=4)
    baseline = {
        "mtu3d_query_features": torch.randn(1, 3, 8),
        "ground_logits": torch.randn(1, 3),
        "og3d_logits": torch.randn(1, 3),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
    }
    output = adapter.apply(baseline, batch)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_task_adapter_uses_no_point_or_goal_coordinate_fields() -> None:
    adapter = FrozenMTU3DTaskResidual(hidden_size=8, rank=4)
    with torch.no_grad():
        adapter.gate_raw.fill_(0.5)
    baseline = {
        "mtu3d_query_features": torch.randn(1, 4, 8),
        "ground_logits": torch.randn(1, 4),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.ones(1, 4, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    first = adapter.apply(baseline, batch)
    batch_with_forbidden_extras = {
        **batch,
        "point_cloud": torch.randn(99, 3),
        "goal_coordinates": torch.randn(3),
        "reference_path": torch.randn(10, 3),
    }
    second = adapter.apply(baseline, batch_with_forbidden_extras)
    assert torch.equal(first["ground_logits"], second["ground_logits"])
    assert torch.equal(first["decision_logits"], second["decision_logits"])


def test_v123_decoupled_zero_gates_are_exact_baseline() -> None:
    adapter = FrozenMTU3DDecoupledTaskResidualV123(hidden_size=8, rank=4)
    baseline = {
        "mtu3d_query_features": torch.randn(1, 4, 8),
        "ground_logits": torch.randn(1, 4),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.ones(1, 4, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    output = adapter.apply(baseline, batch)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert adapter.audit()["uses_point_features"] is False


def test_v123_ground_and_decision_gates_are_independent() -> None:
    adapter = FrozenMTU3DDecoupledTaskResidualV123(hidden_size=8, rank=4)
    baseline = {
        "mtu3d_query_features": torch.randn(1, 4, 8),
        "ground_logits": torch.randn(1, 4),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.ones(1, 4, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    with torch.no_grad():
        adapter.ground_gate_raw.fill_(0.5)
        adapter.decision_gate_raw.zero_()
    output = adapter.apply(baseline, batch)
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v132_uses_official_prompt_but_zero_gate_is_exact() -> None:
    torch.manual_seed(7)
    adapter = FrozenMTU3DGoalConditionedTaskResidualV132(
        hidden_size=8,
        rank=4,
        prompt_vocab_size=10,
        prompt_special_token_floor=8,
    )
    baseline = {
        "mtu3d_query_features": torch.randn(1, 4, 8),
        "ground_logits": torch.randn(1, 4),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.ones(1, 4, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
        "prompt": torch.tensor([[8.0, 1.0, 9.0]]),
        "prompt_pad_masks": torch.ones(1, 3, dtype=torch.bool),
    }
    off = adapter.apply(baseline, batch)
    assert torch.equal(off["ground_logits"], baseline["ground_logits"])
    assert torch.equal(off["decision_logits"], baseline["decision_logits"])
    with torch.no_grad():
        adapter.ground_gate_raw.fill_(0.5)
        adapter.decision_gate_raw.fill_(0.5)
    first = adapter.apply(baseline, batch)
    second = adapter.apply(
        baseline,
        {**batch, "prompt": torch.tensor([[8.0, 2.0, 9.0]])},
    )
    assert not torch.allclose(first["ground_logits"], second["ground_logits"])
    audit = adapter.audit()
    assert audit["uses_official_goal_category_prompt"] is True
    assert audit["uses_point_features"] is False
    assert audit["uses_goal_coordinates"] is False


def test_v134_uses_only_native_mtu3d_segment_memories() -> None:
    torch.manual_seed(11)
    adapter = FrozenMTU3DVisualSemanticTaskResidualV134(
        hidden_size=8,
        rank=4,
        prompt_vocab_size=10,
        prompt_special_token_floor=8,
    )
    baseline = {
        "mtu3d_query_features": torch.randn(1, 4, 8),
        "ground_logits": torch.randn(1, 4),
        "decision_logits": torch.randn(1, 2),
    }
    batch = {
        "query_pad_masks": torch.ones(1, 4, dtype=torch.bool),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
        "prompt": torch.tensor([[8.0, 1.0, 9.0]]),
        "prompt_pad_masks": torch.ones(1, 3, dtype=torch.bool),
        "mv_seg_fts": torch.randn(1, 2, 8),
        "mv_seg_pad_masks": torch.ones(1, 2, dtype=torch.bool),
        "vocab_seg_fts": torch.randn(1, 2, 8),
        "vocab_seg_pad_masks": torch.ones(1, 2, dtype=torch.bool),
    }
    off = adapter.apply(baseline, batch)
    assert torch.equal(off["ground_logits"], baseline["ground_logits"])
    assert torch.equal(off["decision_logits"], baseline["decision_logits"])
    with torch.no_grad():
        adapter.ground_gate_raw.fill_(0.5)
        adapter.decision_gate_raw.fill_(0.5)
    first = adapter.apply(baseline, batch)
    second = adapter.apply(
        baseline,
        {**batch, "mv_seg_fts": torch.flip(batch["mv_seg_fts"], dims=(-1,))},
    )
    assert not torch.allclose(first["ground_logits"], second["ground_logits"])
    audit = adapter.audit()
    assert audit["uses_native_mtu3d_mv_segment_features"] is True
    assert audit["uses_extra_perception_model"] is False
    assert audit["uses_point_features"] is False
