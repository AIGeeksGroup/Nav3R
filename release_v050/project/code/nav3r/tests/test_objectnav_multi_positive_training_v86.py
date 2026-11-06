from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
)
SPEC = importlib.util.spec_from_file_location("objectnav_v86_trainer", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

LOSS_SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "train_online_candidate_local_ptv3_mtu3d_v26.py"
)
LOSS_SPEC = importlib.util.spec_from_file_location(
    "objectnav_v86_losses", LOSS_SCRIPT
)
assert LOSS_SPEC is not None and LOSS_SPEC.loader is not None
LOSS_MODULE = importlib.util.module_from_spec(LOSS_SPEC)
LOSS_SPEC.loader.exec_module(LOSS_MODULE)


def test_v86_grounding_follows_decision_class_then_any_positive() -> None:
    logits = torch.tensor([[9.0, 8.0, 7.0, 6.0]])
    batch = {
        "query_pad_masks": torch.tensor([[True, True, True, True]]),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    targets = {
        "ground": torch.tensor([2]),
        "ground_mask": torch.tensor([[False, False, True, True]]),
        "ground_multi_positive": torch.tensor([True]),
        "decision": torch.tensor([0]),
    }
    metrics = MODULE.grounding_metrics(logits, batch, targets)
    assert metrics["global_ground_prediction"] == 0
    assert metrics["global_ground_correct"] == 0
    assert metrics["class_ground_prediction"] == 2
    assert metrics["class_ground_correct"] == 1
    assert metrics["ground_prediction"] == 2
    assert metrics["ground_correct"] == 1
    assert metrics["positive_count"] == 2


def test_legacy_label_keeps_historical_global_argmax_metric() -> None:
    logits = torch.tensor([[9.0, 8.0, 7.0, 6.0]])
    batch = {
        "query_pad_masks": torch.tensor([[True, True, True, True]]),
        "real_obj_pad_masks": torch.tensor([[True, True, False, False]]),
    }
    targets = {
        "ground": torch.tensor([2]),
        "ground_mask": torch.tensor([[False, False, True, False]]),
        "ground_multi_positive": torch.tensor([False]),
        "decision": torch.tensor([0]),
    }
    metrics = MODULE.grounding_metrics(logits, batch, targets)
    assert metrics["class_ground_correct"] == 1
    assert metrics["ground_prediction"] == 0
    assert metrics["ground_correct"] == 0


def test_v86_listwise_loss_rewards_mass_on_any_positive() -> None:
    targets = {
        "ground_mask": torch.tensor([[False, True, True, False]]),
    }
    weak = torch.tensor([[0.0, -2.0, -2.0, 0.0]])
    one_positive_strong = torch.tensor([[0.0, 3.0, -2.0, 0.0]])
    both_positives_strong = torch.tensor([[0.0, 3.0, 3.0, 0.0]])

    weak_loss = LOSS_MODULE.multi_positive_listwise_loss(weak, targets)
    one_loss = LOSS_MODULE.multi_positive_listwise_loss(
        one_positive_strong, targets
    )
    both_loss = LOSS_MODULE.multi_positive_listwise_loss(
        both_positives_strong, targets
    )

    assert one_loss < weak_loss
    assert both_loss < one_loss


def test_v86_max_listwise_matches_class_restricted_any_positive_top1() -> None:
    targets = {
        "ground_mask": torch.tensor([[False, True, True, False, False]]),
        "ground_candidate_mask": torch.tensor(
            [[False, True, True, True, False]]
        ),
    }
    wrong_class_distractor = torch.tensor([[99.0, 1.0, 0.0, 2.0, 98.0]])
    correct_top1 = torch.tensor([[99.0, 3.0, 0.0, 2.0, 98.0]])
    assert LOSS_MODULE.multi_positive_max_listwise_loss(
        correct_top1, targets
    ) < LOSS_MODULE.multi_positive_max_listwise_loss(
        wrong_class_distractor, targets
    )


def test_v86_top1_margin_uses_best_positive_and_teacher_class_only() -> None:
    targets = {
        "ground_mask": torch.tensor([[False, True, True, False, False]]),
        "ground_candidate_mask": torch.tensor(
            [[False, True, True, True, False]]
        ),
    }
    good = torch.tensor([[99.0, 3.0, -3.0, 2.0, 98.0]])
    bad = torch.tensor([[99.0, 1.0, -3.0, 2.0, 98.0]])
    assert LOSS_MODULE.multi_positive_top1_margin_loss(
        good, targets, margin=0.5
    ).item() == 0.0
    assert LOSS_MODULE.multi_positive_top1_margin_loss(
        bad, targets, margin=0.5
    ).item() == 1.5
