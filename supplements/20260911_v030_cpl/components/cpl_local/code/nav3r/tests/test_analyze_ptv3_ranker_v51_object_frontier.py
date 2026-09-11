import pytest

from scripts.analyze_ptv3_ranker_v51_object_frontier import binary_auc


def test_binary_auc_perfect_and_tied() -> None:
    assert binary_auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert binary_auc([1.0], [1.0]) == 0.5


def test_binary_auc_requires_both_classes() -> None:
    assert binary_auc([], [0.0]) is None
    assert binary_auc([1.0], []) is None
