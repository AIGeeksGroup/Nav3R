from __future__ import annotations

import torch

from scripts.train_frozen_mtu3d_objectnav_task_adapter_v119 import (
    objectnav_task_loss,
    row_metrics,
    task_checkpoint_selection_key,
)


def _targets() -> dict[str, torch.Tensor]:
    return {
        "ground_mask": torch.tensor([[False, True, True, False]]),
        "ground_candidate_mask": torch.tensor([[False, True, True, False]]),
        "decision": torch.tensor([1]),
    }


def test_v119_any_positive_grounding_is_class_restricted() -> None:
    output = {
        # Candidate 0 is globally largest but outside the teacher object class.
        "ground_logits": torch.tensor([[100.0, 1.0, 2.0, 50.0]]),
        "decision_logits": torch.tensor([[0.0, 3.0]]),
    }
    metrics = row_metrics(output, _targets())
    assert metrics["ground_prediction"] == 2
    assert metrics["ground_correct"] == 1
    assert metrics["decision_correct"] == 1
    assert metrics["joint_correct"] == 1


def test_v119_loss_rewards_a_legal_positive_and_correct_decision() -> None:
    good = {
        "ground_logits": torch.tensor([[100.0, -2.0, 4.0, 50.0]]),
        "decision_logits": torch.tensor([[-2.0, 3.0]]),
    }
    bad = {
        "ground_logits": torch.tensor([[100.0, -2.0, -1.0, 50.0]]),
        "decision_logits": torch.tensor([[3.0, -2.0]]),
    }
    assert objectnav_task_loss(good, _targets()) < objectnav_task_loss(
        bad, _targets()
    )


def test_v119_probability_mass_keeps_all_teacher_positives_legal() -> None:
    targets = _targets()
    concentrated = {
        "ground_logits": torch.tensor([[100.0, torch.log(torch.tensor(2.0)), -100.0, 50.0]]),
        "decision_logits": torch.tensor([[0.0, 0.0]]),
    }
    distributed = {
        "ground_logits": torch.tensor([[100.0, 0.0, 0.0, 50.0]]),
        "decision_logits": torch.tensor([[0.0, 0.0]]),
    }
    assert torch.allclose(
        objectnav_task_loss(
            concentrated,
            targets,
            positive_set_objective="probability_mass",
        ),
        objectnav_task_loss(
            distributed,
            targets,
            positive_set_objective="probability_mass",
        ),
        atol=1.0e-6,
    )


def test_v119_checkpoint_selection_prefers_a_predeclared_gate_pass() -> None:
    failing_higher_joint = {
        "task": {
            "joint_accuracy": 0.30,
            "ground_accuracy": 0.34,
            "decision_accuracy": 0.80,
            "mean_loss": 3.0,
        },
        "gate": {"passed": False},
    }
    passing = {
        "task": {
            "joint_accuracy": 0.27,
            "ground_accuracy": 0.36,
            "decision_accuracy": 0.75,
            "mean_loss": 3.5,
        },
        "gate": {"passed": True},
    }
    assert task_checkpoint_selection_key(passing) > (
        task_checkpoint_selection_key(failing_higher_joint)
    )
