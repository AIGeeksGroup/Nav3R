from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory_v101 import (
    MTU3DPTV3CandidateMemoryV101System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v99 import fixture


def test_v101_model_math_is_v99_and_zero_gate_is_exact_baseline() -> None:
    source, batch, cache = fixture()
    system = MTU3DPTV3CandidateMemoryV101System(
        source.point_encoder,
        source.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    audit = system.point_memory_adapter.audit()
    assert audit["model_math_identical_to_v99"] is True
    assert audit["ground_scorer_train_rows_require_frozen_decision_correct"] is True
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
