from __future__ import annotations

import torch

from nav3r.integration.mtu3d_ptv3_candidate_memory import (
    configure_frozen_candidate_memory_training,
)
from nav3r.integration.mtu3d_ptv3_candidate_memory_v77 import (
    MTU3DPTV3CandidateMemoryV77System,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _fixture():
    old, batch, cache = _v76_fixture()
    system = MTU3DPTV3CandidateMemoryV77System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
    )
    return system, batch, cache


def _forward(system, batch, local, *, gate_mode="raw"):
    baseline = system.navigation_model(dict(batch))
    return system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode=gate_mode
    )


def test_v77_frontier_semantic_aux_is_invariant_to_semantic_shuffle():
    system, batch, cache = _fixture()
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    local = system.prepare_local_memory(batch, cache)
    correct = _forward(system, batch, local)
    changed = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    changed["local_semantic_features"][:, 0] *= -2.0
    changed["local_semantic_features"][:, 1] += 7.0
    shuffled = _forward(system, batch, changed)
    assert not torch.equal(
        correct["ptv3_semantic_aux_ground_logits"][:, :1],
        shuffled["ptv3_semantic_aux_ground_logits"][:, :1],
    )
    assert torch.equal(
        correct["ptv3_semantic_aux_ground_logits"][:, 1:2],
        shuffled["ptv3_semantic_aux_ground_logits"][:, 1:2],
    )


def test_v77_ptv3_zero_is_exact_and_only_bridge_trains():
    system, batch, cache = _fixture()
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    report = configure_frozen_candidate_memory_training(system)
    audit = report["architecture_audit"]
    assert audit["object_semantics_applied_to_real_object_candidates_only"] is True
    local = system.prepare_local_memory(batch, cache)
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), zero_ptv3_backbone(local), baseline_output=baseline, gate_mode="raw"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert all(
        not parameter.requires_grad
        for parameter in system.navigation_model.parameters()
    )
