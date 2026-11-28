import torch

from scripts.train_ptv3_candidate_token_ranker_v43 import (
    checkpoint_selection_key,
    finish_accumulated_optimizer_step,
    hierarchical_causal_specificity_gate,
    multi_positive_hardest_negative_loss,
    multi_positive_log_probability,
    multi_positive_mass_listwise_loss,
    multi_positive_max_listwise_loss,
    positive_mask_tensor,
)


def test_v110_accumulation_is_exact_mean_gradient() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    for target in (1.2, 1.4):
        loss = (model(torch.ones(1, 1)) - target).square().mean()
        (loss / 2.0).backward()
    assert finish_accumulated_optimizer_step(
        model, optimizer, accumulated_rows=2, target_rows=2
    )
    assert torch.allclose(model.weight, torch.tensor([[1.06]]))


def test_v110_partial_accumulation_rescales_to_observed_mean() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = (model(torch.ones(1, 1)) - 1.2).square().mean()
    (loss / 2.0).backward()
    assert finish_accumulated_optimizer_step(
        model, optimizer, accumulated_rows=1, target_rows=2
    )
    assert torch.allclose(model.weight, torch.tensor([[1.04]]))


def test_v109_hierarchical_selection_rejects_low_accuracy_random_loss() -> None:
    random_initialization = {
        "mean_loss": 4.5,
        "top1_accuracy": 0.14,
        "type_decision_accuracy": 0.51,
        "joint_accuracy": 0.04,
    }
    trained = {
        "mean_loss": 5.1,
        "top1_accuracy": 0.26,
        "type_decision_accuracy": 0.58,
        "joint_accuracy": 0.17,
    }
    assert checkpoint_selection_key(
        trained, hierarchical=True, minimum_ground_accuracy=0.248
    ) > (
        checkpoint_selection_key(
            random_initialization,
            hierarchical=True,
            minimum_ground_accuracy=0.248,
        )
    )
    assert checkpoint_selection_key(trained, hierarchical=False) < (
        checkpoint_selection_key(random_initialization, hierarchical=False)
    )


def test_v109_absolute_gate_precedes_small_joint_difference() -> None:
    qualified = {
        "mean_loss": 5.0,
        "top1_accuracy": 0.25,
        "type_decision_accuracy": 0.58,
        "joint_accuracy": 0.15,
    }
    higher_joint_but_unqualified = {
        "mean_loss": 4.0,
        "top1_accuracy": 0.27,
        "type_decision_accuracy": 0.57,
        "joint_accuracy": 0.16,
    }
    assert checkpoint_selection_key(
        qualified, hierarchical=True, minimum_ground_accuracy=0.248
    ) > checkpoint_selection_key(
        higher_joint_but_unqualified,
        hierarchical=True,
        minimum_ground_accuracy=0.248,
    )


def test_v102_positive_mask_validates_class_and_multiple_targets() -> None:
    local = {
        "query_valid": torch.tensor([[True, True, True, False]]),
        "candidate_is_object": torch.tensor([[True, True, False, False]]),
    }
    row = {
        "schema": "nav3r-objectnav-training-teacher/v86",
        "target_candidate_index": 0,
        "target_candidate_indices": [0, 1],
        "target_positive_count": 2,
        "decision_label": 1,
    }
    assert torch.equal(
        positive_mask_tensor(row, local),
        torch.tensor([[True, True, False, False]]),
    )


def test_v102_losses_reward_any_positive_top1() -> None:
    positive = torch.tensor([[True, True, False, False]])
    valid = torch.tensor([[True, True, True, False]])
    good = torch.tensor([[0.0, 3.0, 1.0, float("-inf")]])
    bad = torch.tensor([[0.0, 1.0, 3.0, float("-inf")]])
    assert multi_positive_max_listwise_loss(good, positive, valid) < (
        multi_positive_max_listwise_loss(bad, positive, valid)
    )
    assert multi_positive_log_probability(good, positive, valid) > (
        multi_positive_log_probability(bad, positive, valid)
    )
    assert multi_positive_hardest_negative_loss(
        good, positive, valid, 0.2
    ) == 0
    assert multi_positive_hardest_negative_loss(
        bad, positive, valid, 0.2
    ) > 0


def test_probability_mass_objective_does_not_penalize_a_second_valid_positive() -> None:
    positive = torch.tensor([[True, True, False]])
    valid = torch.ones_like(positive)
    concentrated = torch.tensor([[torch.log(torch.tensor(2.0)), -100.0, 0.0]])
    distributed = torch.tensor([[0.0, 0.0, 0.0]])
    assert torch.allclose(
        multi_positive_mass_listwise_loss(concentrated, positive, valid),
        multi_positive_mass_listwise_loss(distributed, positive, valid),
        atol=1.0e-6,
    )
    assert multi_positive_max_listwise_loss(concentrated, positive, valid) < (
        multi_positive_max_listwise_loss(distributed, positive, valid)
    )


def test_v102_specificity_gate_rejects_coordinate_insensitive_ranker() -> None:
    conditions = {
        "correct": {"top1_accuracy": 0.2837},
        "coordinate_shuffle": {"top1_accuracy": 0.2778},
        "semantic_shuffle": {"top1_accuracy": 0.2151},
        "ptv3_backbone_zero": {"top1_accuracy": 0.1046},
    }
    gate = hierarchical_causal_specificity_gate(conditions)
    assert gate[
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle"
    ] is False
    assert gate["correct_ground_gain_at_least_3pp_over_ptv3_zero"] is True


def test_v102_specificity_gate_accepts_all_predeclared_margins() -> None:
    conditions = {
        "correct": {"top1_accuracy": 0.30},
        "coordinate_shuffle": {"top1_accuracy": 0.28},
        "semantic_shuffle": {"top1_accuracy": 0.25},
        "ptv3_backbone_zero": {"top1_accuracy": 0.20},
    }
    assert all(hierarchical_causal_specificity_gate(conditions).values())


def test_v140_geometry_explicit_variant_is_predeclared() -> None:
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[2]
        / "scripts"
        / "train_ptv3_candidate_token_ranker_v43.py"
    ).read_text(encoding="utf-8")
    assert '"v140_geometric_shell_hierarchical"' in source
    assert "CandidateLocalPTV3GeometricShellRankerV140" in source
