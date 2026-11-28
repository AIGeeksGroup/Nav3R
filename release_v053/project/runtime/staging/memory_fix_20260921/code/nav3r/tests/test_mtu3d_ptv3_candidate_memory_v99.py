from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v99 import (
    MTU3DCandidateLocalPointMemoryV99,
    MTU3DPTV3CandidateMemoryV99System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v77 import (
    _fixture as _v77_fixture,
)
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    zero_ptv3_backbone,
)


def fixture():
    old, batch, cache = _v77_fixture()
    system = MTU3DPTV3CandidateMemoryV99System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, True, False]])
    return system, batch, cache


def test_v99_class_centered_score_is_bounded_and_ignores_empty_candidates() -> None:
    score = torch.tensor([[5.0, 1.0, 9.0, -2.0]])
    delta = MTU3DCandidateLocalPointMemoryV99._class_normalize(
        score, torch.tensor([[True, True, False, True]])
    )
    assert delta[0, 2].item() == 0.0
    assert abs(delta[0, [0, 1, 3]].mean().item()) < 0.1
    assert bool((delta.abs() <= 1.0).all())


def test_v99_singleton_candidate_class_has_finite_backward() -> None:
    score = torch.tensor([[5.0, 1.0, 9.0]], requires_grad=True)
    # The third candidate is the only active frontier, matching the real
    # 130-object + 1-frontier failure mode.
    delta = MTU3DCandidateLocalPointMemoryV99._class_normalize(
        score, torch.tensor([[False, False, True]])
    )
    delta.square().sum().backward()
    assert score.grad is not None
    assert torch.isfinite(score.grad).all()


def test_v99_zero_gates_and_ptv3_zero_are_exact_frozen_baseline() -> None:
    system, batch, cache = fixture()
    configure_frozen_candidate_memory_training(system)
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(public["ground_logits"], baseline["ground_logits"])
    assert torch.equal(public["decision_logits"], baseline["decision_logits"])

    with torch.no_grad():
        system.point_memory_adapter.object_logit_gate_raw.fill_(0.5)
        system.point_memory_adapter.frontier_logit_gate_raw.fill_(-0.5)
    zero = system.forward_public_from_local_memory(
        dict(batch),
        zero_ptv3_backbone(local),
        baseline_output=baseline,
        gate_mode="public",
    )
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])


def test_v99_raw_changes_only_ground_and_trains_point_evidence() -> None:
    system, batch, cache = fixture()
    report = configure_frozen_candidate_memory_training(system)
    gate_names = sorted(
        name
        for name in report["trainable_names"]
        if name.endswith("gate_raw")
    )
    assert gate_names == [
        "point_memory_adapter.frontier_logit_gate_raw",
        "point_memory_adapter.object_logit_gate_raw",
    ]
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    raw = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    assert torch.isfinite(
        raw["ptv3_aux_ground_logits"][batch["query_pad_masks"].bool()]
    ).all()
    assert not torch.equal(raw["ground_logits"], baseline["ground_logits"])
    assert torch.equal(raw["decision_logits"], baseline["decision_logits"])
    raw["ground_logits"][:, :2].square().mean().backward()
    fusion = system.point_memory_adapter.fusion
    assert fusion.point_key.weight.grad is not None
    assert fusion.point_value.weight.grad is not None
    assert all(
        parameter.grad is None
        for parameter in system.navigation_model.parameters()
    )


def test_v99_score_only_is_true_identity_even_if_internal_delta_would_be_nan(
    monkeypatch,
) -> None:
    system, batch, cache = fixture()
    local = system.prepare_local_memory(batch, cache)
    fusion = system.point_memory_adapter.fusion

    def fail_if_called(**kwargs):
        del kwargs
        raise AssertionError("score_only must return before residual construction")

    monkeypatch.setattr(fusion, "_compose_delta", fail_if_called)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.isfinite(output["ground_logits"]).all()
