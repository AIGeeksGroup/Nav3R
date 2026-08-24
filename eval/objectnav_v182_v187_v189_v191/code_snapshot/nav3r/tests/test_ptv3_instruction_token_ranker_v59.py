from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from nav3r.integration.ptv3_instruction_token_ranker_v59 import (
    CandidateLocalPTV3InstructionTokenRankerV59,
)
from nav3r.tests.test_ptv3_candidate_token_ranker_v43 import memory


def ranker() -> CandidateLocalPTV3InstructionTokenRankerV59:
    torch.manual_seed(59)
    return CandidateLocalPTV3InstructionTokenRankerV59(
        goal_token_dim=10,
        point_feature_dim=12,
        semantic_feature_dim=8,
        rank=8,
        num_heads=2,
    )


def goal() -> dict[str, torch.Tensor]:
    torch.manual_seed(60)
    valid = torch.tensor(
        [[True, True, True, False], [True, True, False, False]]
    )
    return {
        "goal_tokens": torch.randn(2, 4, 10),
        "goal_valid": valid,
    }


def test_v59_shapes_masks_and_only_point_instruction_parameters_train() -> None:
    model = ranker()
    local = memory()
    output = model(local, goal(), return_attention=True)
    assert output["logits"].shape == (2, 4)
    assert torch.isneginf(output["logits"][0, 3])
    assert output["candidate_context"].shape == (2, 4, 8)
    loss = F.cross_entropy(output["logits"], torch.tensor([1, 2]))
    loss.backward()
    assert model.goal_projection.weight.grad is not None
    assert model.point_value.weight.grad is not None
    assert model.category_query is None
    assert all(
        "category_query" not in name for name in model.state_dict()
    )


def test_v59_ptv3_zero_is_exact_zero_despite_instruction_and_auxiliary_inputs() -> None:
    model = ranker().eval()
    local = memory()
    local["local_backbone_features"].zero_()
    output = model(local, goal(), return_attention=True)
    logits = output["logits"]
    valid = local["query_valid"]
    assert torch.equal(logits[valid], torch.zeros_like(logits[valid]))
    assert torch.isneginf(logits[~valid]).all()
    assert torch.equal(
        output["candidate_context"],
        torch.zeros_like(output["candidate_context"]),
    )


def test_v59_instruction_change_affects_nonzero_ptv3_scores() -> None:
    model = ranker().eval()
    local = memory()
    first_goal = goal()
    second_goal = copy.deepcopy(first_goal)
    second_goal["goal_tokens"] = torch.roll(
        second_goal["goal_tokens"], shifts=1, dims=0
    )
    first = model(local, first_goal)
    second = model(local, second_goal)
    valid = local["query_valid"]
    assert not torch.allclose(first[valid], second[valid])


def test_v59_masks_invalid_prompt_bytes_and_rejects_missing_instruction() -> None:
    model = ranker().eval()
    local = memory()
    first_goal = goal()
    second_goal = copy.deepcopy(first_goal)
    second_goal["goal_tokens"][~second_goal["goal_valid"]] = 1_000.0
    first = model(local, first_goal)
    second = model(local, second_goal)
    valid = local["query_valid"]
    assert torch.equal(first[valid], second[valid])

    invalid = copy.deepcopy(first_goal)
    invalid["goal_valid"][1].zero_()
    try:
        model(local, invalid)
    except ValueError as error:
        assert "valid prompt token" in str(error)
    else:
        raise AssertionError("v59 accepted an instruction without valid tokens")


def test_v59_audit_declares_frozen_prompt_and_identifiable_value_path() -> None:
    audit = ranker().audit()
    assert audit["schema"].endswith("/v59")
    assert audit["second_language_model_used"] is False
    assert audit["mtu3d_text_encoder_frozen"] is True
    assert audit["global_scene_pool_used"] is False
    assert audit["ptv3_backbone_zero_exact_zero_valid_logits"] is True
    assert audit["instruction_can_create_score_without_ptv3"] is False
