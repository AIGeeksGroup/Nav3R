from __future__ import annotations

import pytest

from scripts.diagnose_normal_objective_alignment import diagnose


def _report(
    raw_nc_values: list[float],
    *,
    raw_acc_offset: float = 0.0,
    raw_comp_offset: float = 0.0,
) -> dict:
    candidates = []
    for index, raw_nc in enumerate(raw_nc_values, start=1):
        candidates.append(
            {
                "name": f"step{index * 50}",
                "metrics": {
                    "raw_acc": 1.0 + raw_acc_offset,
                    "raw_comp": 1.0 + raw_comp_offset,
                    "raw_nc": raw_nc,
                    "metric_acc": 1.0,
                    "metric_comp": 1.0,
                    "metric_nc": raw_nc,
                },
            }
        )
    return {"candidates": candidates, "selected": None}


def test_diagnosis_rejects_an_adverse_normal_weight_change() -> None:
    reference = _report([0.60, 0.61, 0.62])
    changed = _report([0.59, 0.60, 0.615], raw_acc_offset=-0.01)

    result = diagnose(
        reference,
        changed,
        reference_weight=0.05,
        changed_weight=0.075,
    )

    assert result["conclusion"] == "training_proxy_misaligned_with_evaluator_raw_nc"
    assert result["summary"]["raw_nc"]["improved_checkpoint_count"] == 0
    assert result["summary"]["raw_acc"]["mean_relative_improvement"] > 0
    assert result["official_test_set_used"] is False


def test_diagnosis_preserves_a_positive_alignment_signal() -> None:
    result = diagnose(
        _report([0.60, 0.60, 0.60]),
        _report([0.61, 0.59, 0.62]),
        reference_weight=0.05,
        changed_weight=0.075,
    )
    assert result["conclusion"] == "alignment_not_disproved"
    assert result["summary"]["raw_nc"]["improved_checkpoint_count"] == 2


def test_diagnosis_detects_accuracy_tradeoff_without_a_gate_pass() -> None:
    result = diagnose(
        _report([0.60, 0.60, 0.60]),
        _report(
            [0.61, 0.61, 0.61],
            raw_acc_offset=0.01,
            raw_comp_offset=-0.01,
        ),
        reference_weight=0.05,
        changed_weight=0.075,
    )
    assert (
        result["conclusion"]
        == "scalar_normal_weight_trades_away_raw_accuracy_without_gate_pass"
    )
    assert result["changed_report_gate_result"]["eligible_candidate_count"] == 0


def test_diagnosis_requires_the_same_checkpoint_grid() -> None:
    with pytest.raises(ValueError, match="same checkpoint grid"):
        diagnose(
            _report([0.60]),
            _report([0.60, 0.61]),
            reference_weight=0.05,
            changed_weight=0.075,
        )
