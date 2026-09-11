from __future__ import annotations

import copy

import torch

from nav3r.integration.mtu3d_ptv3_selective_poe_v169 import (
    V140SelectiveProductOfExpertsV169,
    V169_ADAPTER_SCHEMA,
)
from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)


def _ranker() -> CandidateLocalPTV3GeometricShellRankerV140:
    torch.manual_seed(169)
    return CandidateLocalPTV3GeometricShellRankerV140(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
        geometry_rank=4,
    ).eval()


def _adapter() -> V140SelectiveProductOfExpertsV169:
    return V140SelectiveProductOfExpertsV169(
        _ranker(),
        query_dim=10,
        hidden_rank=8,
        geometry_rank=3,
        ranker_checkpoint_sha256="v140-test-sha",
    )


def _memory(*, backbone_zero: bool = False) -> dict[str, torch.Tensor | str]:
    torch.manual_seed(170)
    batch, candidates, tokens = 1, 4, 6
    query_locs = torch.randn(batch, candidates, 6)
    offsets = 0.8 * torch.randn(batch, candidates, tokens, 3)
    point_locs = query_locs[..., :3].unsqueeze(-2) + offsets
    distance = torch.linalg.vector_norm(offsets, dim=-1)
    shell = torch.full_like(distance, 2, dtype=torch.long)
    shell[distance < 1.5] = 1
    shell[distance < 0.5] = 0
    mask = torch.ones(batch, candidates, tokens, dtype=torch.bool)
    backbone = torch.randn(batch, candidates, tokens, 12)
    if backbone_zero:
        backbone.zero_()
    return {
        "local_backbone_features": backbone,
        "local_point_locs": point_locs,
        "local_point_distance": distance,
        "local_point_mask": mask,
        "local_shell_index": shell,
        "local_semantic_features": torch.randn(batch, candidates, tokens, 8),
        "local_semantic_mask": mask.clone(),
        "local_confidence": torch.ones(batch, candidates, tokens),
        "local_has_evidence": mask.any(dim=-1),
        "query_locs": query_locs,
        "query_valid": torch.ones(batch, candidates, dtype=torch.bool),
        "candidate_is_object": torch.tensor([[False, True, True, False]]),
        "goal_category_index": torch.tensor([2]),
        "decision_index": torch.tensor([7]),
        "gate_mode": "public",
    }


def _baseline() -> dict[str, torch.Tensor]:
    torch.manual_seed(171)
    return {
        "ground_logits": torch.tensor([[0.3, -0.2, 0.1, -0.1]]),
        "decision_logits": torch.tensor([[0.4, -0.3]]),
        "mtu3d_query_features": torch.randn(1, 4, 10),
    }


def test_v169_initial_public_gate_is_exact_baseline() -> None:
    adapter = _adapter().eval()
    baseline = _baseline()
    output = adapter(baseline, _memory())
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["v169_hard_gate"].eq(0).all()


def test_v169_raw_changes_only_frozen_decision_candidate_class() -> None:
    adapter = _adapter().eval()
    baseline = _baseline()
    memory = _memory()
    memory["gate_mode"] = "raw"
    output = adapter(baseline, memory)
    # Baseline predicts frontier, so object candidates at indices 1/2 are
    # outside the active class and must remain bit-for-bit fixed.
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(
        output["ground_logits"][:, 1:3], baseline["ground_logits"][:, 1:3]
    )
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert torch.equal(
        output["ground_logits"], output["v169_anchor_ground_logits"]
    )
    assert adapter.last_forward_audit()[
        "inactive_class_ground_delta_exact_zero"
    ] is True


def test_v169_ptv3_zero_is_exact_for_raw_and_forced_active_public_gate() -> None:
    adapter = _adapter().eval()
    adapter.advantage_up.bias.data.fill_(4.0)
    baseline = _baseline()
    correct = adapter(baseline, _memory())
    assert correct["v169_hard_gate"].eq(1).all()
    assert not torch.equal(correct["ground_logits"], baseline["ground_logits"])
    zero = _memory(backbone_zero=True)
    output = adapter(baseline, zero)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    zero["gate_mode"] = "raw"
    raw = adapter(baseline, zero)
    assert torch.equal(raw["ground_logits"], baseline["ground_logits"])


def test_v169_coordinate_binding_changes_raw_local_evidence() -> None:
    adapter = _adapter().eval()
    baseline = _baseline()
    memory = _memory()
    memory["gate_mode"] = "raw"
    first = adapter(baseline, memory)
    controlled = copy.deepcopy(memory)
    relative = (
        controlled["local_point_locs"]
        - controlled["query_locs"][..., :3].unsqueeze(-2)
    )
    changed = torch.flip(relative, dims=(1, 2)) * 1.7
    controlled["local_point_locs"] = (
        controlled["query_locs"][..., :3].unsqueeze(-2) + changed
    )
    controlled["local_point_distance"] = torch.linalg.vector_norm(
        changed, dim=-1
    )
    shell = torch.full_like(controlled["local_shell_index"], 2)
    shell[controlled["local_point_distance"] < 1.5] = 1
    shell[controlled["local_point_distance"] < 0.5] = 0
    controlled["local_shell_index"] = shell
    second = adapter(baseline, controlled)
    assert not torch.allclose(
        first["v169_candidate_evidence"], second["v169_candidate_evidence"]
    )


def test_v169_public_straight_through_gate_has_finite_gradient() -> None:
    adapter = _adapter().train()
    baseline = _baseline()
    output = adapter(baseline, _memory())
    assert output["v169_hard_gate"].eq(0).all()
    loss = output["ground_logits"].square().sum()
    loss.backward()
    assert adapter.advantage_up.bias.grad is not None
    assert torch.isfinite(adapter.advantage_up.bias.grad).all()
    assert adapter.advantage_up.bias.grad.abs().max() > 0


def test_v169_raw_expert_and_advantage_gate_have_decoupled_gradients() -> None:
    adapter = _adapter().train()
    memory = _memory()
    memory["gate_mode"] = "raw"
    raw = adapter(_baseline(), memory)
    raw["ground_logits"].square().sum().backward()
    assert adapter.expert_up.weight.grad is not None
    assert adapter.expert_up.weight.grad.abs().max() > 0
    assert adapter.advantage_up.weight.grad is None

    adapter.zero_grad(set_to_none=True)
    public = adapter(_baseline(), _memory())
    torch.nn.functional.binary_cross_entropy_with_logits(
        public["v169_gate_logit"].reshape(-1),
        torch.ones(1),
    ).backward()
    assert adapter.advantage_up.weight.grad is not None
    assert adapter.advantage_up.weight.grad.abs().max() > 0
    assert adapter.expert_up.weight.grad is None


def test_v169_audit_declares_selective_candidate_local_contract() -> None:
    report = _adapter().audit()
    assert report["schema"] == V169_ADAPTER_SCHEMA
    assert report["frozen_mtu3d_decision_logits"] is True
    assert report["candidate_scope"] == "frozen_mtu3d_selected_class_only"
    assert report["candidate_score_calibration"] == "active_class_log_softmax"
    assert report["frozen_v140_product_of_experts_anchor"] is True
    assert report["gate_target_source"] == (
        "frozen_v140_anchor_not_evolving_expert"
    )
    assert report["decision_level_hard_abstention"] is True
    assert report["ptv3_backbone_zero_exact_frozen_baseline"] is True
