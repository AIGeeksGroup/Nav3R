from __future__ import annotations

import torch

from nav3r.integration.objectnav_shared_counterfactual_v152 import (
    V152_COUNTERFACTUAL_SCHEMA,
    build_shared_counterfactual_audit,
    candidate_snapshot_sha256,
)


def _batch() -> dict[str, torch.Tensor]:
    return {
        "query_pad_masks": torch.tensor([[True, True, False]]),
        "real_obj_pad_masks": torch.tensor([[True, False, False]]),
        "query_locs": torch.tensor(
            [[[1.0, 2.0, 3.0], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]]
        ),
    }


def _output(offset: float = 0.0) -> dict[str, torch.Tensor]:
    return {
        "ground_logits": torch.tensor([[1.0 + offset, 0.0, float("-inf")]]),
        "decision_logits": torch.tensor([[0.25, 0.75 + offset]]),
    }


def test_shared_counterfactual_requires_exact_zero_identity() -> None:
    baseline = _output()
    report = build_shared_counterfactual_audit(
        batch=_batch(),
        baseline=baseline,
        correct=_output(0.5),
        zero_point_evidence=_output(),
        ptv3_backbone_zero=_output(),
    )
    assert report["schema"] == V152_COUNTERFACTUAL_SCHEMA
    assert report["strict_zero_identity_passed"] is True
    assert report["correct_minus_baseline"]["ground_logits"]["exact"] is False
    assert report["tolerance_used"] is False


def test_shared_counterfactual_rejects_one_bit_of_non_identity() -> None:
    report = build_shared_counterfactual_audit(
        batch=_batch(),
        baseline=_output(),
        correct=_output(0.5),
        zero_point_evidence=_output(1.0e-7),
        ptv3_backbone_zero=_output(),
    )
    assert report["strict_zero_identity_passed"] is False
    assert (
        report["zero_point_evidence_minus_baseline"]["ground_logits"]
        ["max_abs_delta"]
        > 0.0
    )


def test_candidate_snapshot_hash_covers_locations_and_masks() -> None:
    original = _batch()
    changed = _batch()
    changed["query_locs"][0, 0, 0] += 0.01
    assert candidate_snapshot_sha256(original) != candidate_snapshot_sha256(
        changed
    )

