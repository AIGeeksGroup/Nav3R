from __future__ import annotations

import copy

import torch

from nav3r.integration.mtu3d_ptv3_ground_score_residual_v161 import (
    V140GroundScoreResidualV161,
    V161_ADAPTER_SCHEMA,
    online_mtu3d_candidate_class_mask,
)
from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)


def _ranker() -> CandidateLocalPTV3GeometricShellRankerV140:
    torch.manual_seed(161)
    return CandidateLocalPTV3GeometricShellRankerV140(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
        geometry_rank=4,
    ).eval()


def _memory(*, backbone_zero: bool = False) -> dict[str, torch.Tensor | str]:
    torch.manual_seed(162)
    batch, candidates, tokens = 1, 4, 6
    query_locs = torch.randn(batch, candidates, 6)
    offsets = 0.8 * torch.randn(batch, candidates, tokens, 3)
    point_locs = query_locs[..., :3].unsqueeze(-2) + offsets
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    shell = torch.full_like(distance, 2, dtype=torch.long)
    shell[distance < 1.5] = 1
    shell[distance < 0.5] = 0
    point_mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    backbone = torch.randn(batch, candidates, tokens, 12)
    if backbone_zero:
        backbone.zero_()
    return {
        "local_backbone_features": backbone,
        "local_point_locs": point_locs,
        "local_point_distance": distance,
        "local_point_mask": point_mask,
        "local_shell_index": shell,
        "local_semantic_features": torch.randn(batch, candidates, tokens, 8),
        "local_semantic_mask": point_mask.clone(),
        "local_confidence": torch.ones(batch, candidates, tokens),
        "local_has_evidence": point_mask.any(dim=-1),
        "query_locs": query_locs,
        "query_valid": torch.ones(batch, candidates, dtype=torch.bool),
        "candidate_is_object": torch.tensor([[False, True, True, False]]),
        "goal_category_index": torch.tensor([2]),
        "decision_index": torch.tensor([7]),
        "gate_mode": "public",
    }


def _baseline() -> dict[str, torch.Tensor]:
    return {
        "ground_logits": torch.tensor([[0.3, -0.2, 0.1, -0.1]]),
        "decision_logits": torch.tensor([[0.4, -0.3]]),
    }


def _adapter() -> V140GroundScoreResidualV161:
    return V140GroundScoreResidualV161(
        _ranker(), hidden_rank=4, ranker_checkpoint_sha256="v140-test-sha"
    )


def test_v161_step0_and_off_mode_are_exact_frozen_baseline() -> None:
    adapter = _adapter()
    baseline = _baseline()
    output = adapter(baseline, _memory())
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    adapter.scale_raw.data.fill_(1.0)
    memory = _memory()
    memory["gate_mode"] = "off"
    output = adapter(baseline, memory)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v161_raw_changes_ground_only_and_ptv3_zero_is_exact_baseline() -> None:
    adapter = _adapter()
    baseline = _baseline()
    correct = _memory()
    correct["gate_mode"] = "raw"
    output = adapter(baseline, correct)
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    zero = _memory(backbone_zero=True)
    zero["gate_mode"] = "raw"
    output = adapter(baseline, zero)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v161_coordinate_binding_changes_explicit_candidate_residual() -> None:
    adapter = _adapter()
    baseline = _baseline()
    baseline["decision_logits"] = torch.tensor([[-0.3, 0.4]])
    memory = _memory()
    memory["gate_mode"] = "raw"
    first = adapter(baseline, memory)["ground_logits"]
    controlled = copy.deepcopy(memory)
    relative = (
        controlled["local_point_locs"]
        - controlled["query_locs"][..., :3].unsqueeze(-2)
    )
    changed_relative = torch.flip(relative, dims=(1, 2)) * 1.7
    controlled["local_point_locs"] = (
        controlled["query_locs"][..., :3].unsqueeze(-2) + changed_relative
    )
    controlled["local_point_distance"] = torch.linalg.vector_norm(
        changed_relative, dim=-1
    )
    shell = torch.full_like(controlled["local_shell_index"], 2)
    shell[controlled["local_point_distance"] < 1.5] = 1
    shell[controlled["local_point_distance"] < 0.5] = 0
    controlled["local_shell_index"] = shell
    second = adapter(baseline, controlled)["ground_logits"]
    assert not torch.allclose(first, second)


def test_v161_matches_online_forced_frontier_and_masks_inactive_class() -> None:
    valid = torch.ones(1, 4, dtype=torch.bool)
    is_object = torch.tensor([[False, True, True, False]])
    # The logits prefer objects, but indices 0..3 are forced frontier online.
    active, prediction = online_mtu3d_candidate_class_mask(
        torch.tensor([[-3.0, 3.0]]),
        is_object,
        valid,
        torch.tensor([3]),
    )
    assert prediction.tolist() == [0]
    assert active.tolist() == [[True, False, False, True]]

    adapter = _adapter()
    memory = _memory()
    memory["gate_mode"] = "raw"
    memory["decision_index"] = torch.tensor([3])
    baseline = _baseline()
    output = adapter(baseline, memory)
    delta = output["ground_logits"] - baseline["ground_logits"]
    assert torch.equal(delta[:, 1:3], torch.zeros_like(delta[:, 1:3]))
    assert output["v161_online_decision_prediction"].tolist() == [0]


def test_v161_after_warmup_uses_predicted_object_class_only() -> None:
    adapter = _adapter()
    memory = _memory()
    memory["gate_mode"] = "raw"
    memory["decision_index"] = torch.tensor([4])
    baseline = _baseline()
    # decision logits prefer frontier in _baseline; flip them to object.
    baseline["decision_logits"] = torch.tensor([[-0.3, 0.4]])
    output = adapter(baseline, memory)
    delta = output["ground_logits"] - baseline["ground_logits"]
    assert torch.equal(delta[:, [0, 3]], torch.zeros_like(delta[:, [0, 3]]))
    assert output["v161_online_decision_prediction"].tolist() == [1]


def test_v161_audit_declares_ground_only_final_score_interface() -> None:
    report = _adapter().audit()
    assert report["schema"] == V161_ADAPTER_SCHEMA
    assert report["v140_final_ground_logits_used"] is True
    assert report["v140_geometry_score_residual_used"] is True
    assert report["per_candidate_features_preserved"] is True
    assert report["global_scene_pool_used"] is False
    assert report["mtu3d_decision_logits_modified"] is False
    assert report["v140_type_logits_used_for_deployment"] is False
