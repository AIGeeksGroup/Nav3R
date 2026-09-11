from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from nav3r.integration.mtu3d_ptv3_joint_action_fusion_v166 import (
    V140MTU3DJointActionFusionV166,
    V166_ADAPTER_SCHEMA,
    _masked_standardize,
    online_mtu3d_candidate_class_mask,
)
from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
    CandidateLocalPTV3GeometricShellRankerV140,
)


def _ranker() -> CandidateLocalPTV3GeometricShellRankerV140:
    torch.manual_seed(166)
    return CandidateLocalPTV3GeometricShellRankerV140(
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
        geometry_rank=4,
    ).eval()


def _memory(*, backbone_zero: bool = False) -> dict[str, torch.Tensor | str]:
    torch.manual_seed(167)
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
    torch.manual_seed(168)
    return {
        "ground_logits": torch.tensor([[0.3, -0.2, 0.1, -0.1]]),
        "decision_logits": torch.tensor([[0.4, -0.3]]),
        "mtu3d_query_features": torch.randn(1, 4, 10),
    }


def _adapter() -> V140MTU3DJointActionFusionV166:
    return V140MTU3DJointActionFusionV166(
        _ranker(),
        query_dim=10,
        hidden_rank=8,
        geometry_rank=3,
        ranker_checkpoint_sha256="v140-test-sha",
    )


def test_v166_step0_and_off_mode_are_exact_frozen_baseline() -> None:
    adapter = _adapter()
    baseline = _baseline()
    output = adapter(baseline, _memory())
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    adapter.candidate_scale_raw.data.fill_(1.0)
    adapter.type_scale_raw.data.fill_(1.0)
    memory = _memory()
    memory["gate_mode"] = "off"
    output = adapter(baseline, memory)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v166_raw_changes_joint_action_and_ptv3_zero_is_exact_baseline() -> None:
    adapter = _adapter()
    baseline = _baseline()
    correct = _memory()
    correct["gate_mode"] = "raw"
    output = adapter(baseline, correct)
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert not torch.equal(output["decision_logits"], baseline["decision_logits"])
    zero = _memory(backbone_zero=True)
    zero["gate_mode"] = "raw"
    output = adapter(baseline, zero)
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v166_coordinate_binding_changes_cross_attention_and_scores() -> None:
    adapter = _adapter()
    baseline = _baseline()
    memory = _memory()
    memory["gate_mode"] = "raw"
    first = adapter(baseline, memory)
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
    second = adapter(baseline, controlled)
    assert not torch.allclose(
        first["v166_candidate_cross_context"],
        second["v166_candidate_cross_context"],
    )
    assert not torch.allclose(first["ground_logits"], second["ground_logits"])


def test_v166_forced_scan_keeps_decision_baseline() -> None:
    adapter = _adapter()
    memory = _memory()
    memory["gate_mode"] = "raw"
    memory["decision_index"] = torch.tensor([3])
    baseline = _baseline()
    output = adapter(baseline, memory)
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])
    assert output["v166_online_decision_prediction"].tolist() == [0]


def test_v166_conservative_deployment_preserves_type_and_halves_candidate_delta() -> None:
    adapter = _adapter()
    adapter.candidate_scale_raw.data.fill_(1.0)
    adapter.type_scale_raw.data.fill_(1.0)
    baseline = _baseline()
    memory = _memory()
    full = adapter(baseline, memory)
    full_delta = full["ground_logits"] - baseline["ground_logits"]
    assert not torch.equal(full["decision_logits"], baseline["decision_logits"])

    adapter.configure_deployment_multipliers(candidate=0.5, candidate_type=0.0)
    conservative = adapter(baseline, memory)
    conservative_delta = conservative["ground_logits"] - baseline["ground_logits"]
    assert torch.allclose(conservative_delta, 0.5 * full_delta, atol=1e-7, rtol=1e-6)
    assert torch.equal(conservative["decision_logits"], baseline["decision_logits"])
    audit = adapter.last_forward_audit()
    assert audit["deployment_candidate_scale_multiplier"] == 0.5
    assert audit["deployment_type_scale_multiplier"] == 0.0
    assert audit["decision_logits_exact_baseline"] is True

    zero = adapter(baseline, _memory(backbone_zero=True))
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])


def test_v166_conservative_deployment_rejects_multiplier_outside_unit_interval() -> None:
    adapter = _adapter()
    with pytest.raises(ValueError, match="multipliers must be in"):
        adapter.configure_deployment_multipliers(candidate=1.01)


def test_v166_candidate_without_point_evidence_is_exact_finite_baseline() -> None:
    adapter = _adapter()
    baseline = _baseline()
    memory = _memory()
    memory["gate_mode"] = "raw"
    target = 1
    memory["local_point_mask"][:, target].zero_()
    memory["local_semantic_mask"][:, target].zero_()
    memory["local_confidence"][:, target].zero_()
    memory["local_has_evidence"] = memory["local_point_mask"].any(dim=-1)
    # Masked slots are semantically undefined.  Even if an upstream frozen
    # representation contains a non-finite sentinel, the no-evidence
    # candidate must be isolated before its residual reaches MTU3D.
    memory["local_backbone_features"][:, target].fill_(torch.nan)
    memory["local_semantic_features"][:, target].fill_(torch.nan)
    original_forward = adapter.ranker.forward

    def poisoned_ranker_forward(
        point_memory: dict[str, torch.Tensor | str],
        category_index: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        ranked = original_forward(
            point_memory, category_index, return_attention=return_attention
        )
        assert isinstance(ranked, dict)
        ranked = dict(ranked)
        for key in ("logits", "geometry_score_residual"):
            ranked[key] = ranked[key].clone()
            ranked[key][:, target] = torch.nan
        return ranked

    adapter.ranker.forward = poisoned_ranker_forward  # type: ignore[method-assign]
    output = adapter(baseline, memory)
    assert torch.isfinite(output["ground_logits"]).all()
    assert torch.equal(
        output["ground_logits"][:, target], baseline["ground_logits"][:, target]
    )
    assert output["v166_candidate_residual"][:, target].eq(0).all()


def test_v166_online_mask_matches_official_forced_frontier() -> None:
    valid = torch.ones(1, 4, dtype=torch.bool)
    is_object = torch.tensor([[False, True, True, False]])
    active, prediction = online_mtu3d_candidate_class_mask(
        torch.tensor([[-3.0, 3.0]]), is_object, valid, torch.tensor([3])
    )
    assert prediction.tolist() == [0]
    assert active.tolist() == [[True, False, False, True]]


def test_v166_audit_declares_candidate_local_joint_interface() -> None:
    report = _adapter().audit()
    assert report["schema"] == V166_ADAPTER_SCHEMA
    assert report["v140_final_ground_logits_used"] is True
    assert report["v140_geometry_score_residual_used"] is True
    assert report["v140_type_logits_used_for_deployment"] is True
    assert report["mtu3d_candidate_query_features_used"] is True
    assert report["candidate_local_ptv3_tokens_cross_attended"] is True
    assert report["global_scene_pool_used"] is False
    assert report["mtu3d_decision_logits_modified_after_forced_scan"] is True


def test_v166_training_matches_correct_and_control_gate_modes() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "train_mtu3d_ptv3_joint_action_fusion_v166.py"
    ).read_text(encoding="utf-8")
    marker = (
        '        elif args.fusion_mode == "objectnav_v166":\n'
        "            hard_name ="
    )
    start = source.index(marker)
    branch = source[start : source.index("        loss = (", start)]
    assert "hard_output = point_output(" in branch
    assert "gate_mode=training_gate_mode" in branch
    assert "v166_gate_mode_parity_steps += 1" in branch


def test_v166_masked_standardize_zero_variance_has_finite_backward() -> None:
    for valid in (
        torch.tensor([[True, True, True, True]]),
        torch.tensor([[True, False, False, False]]),
    ):
        values = torch.zeros(1, 4, requires_grad=True)
        standardized = _masked_standardize(values, valid)
        standardized.square().sum().backward()
        assert torch.isfinite(standardized).all()
        assert values.grad is not None
        assert torch.isfinite(values.grad).all()
