import json

import pytest

from scripts.select_local_confidence_candidate import (
    score_local_confidence_candidates,
    verify_metrics_weights,
)


def _metrics() -> dict[str, float]:
    metrics = {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "raw_nc": 1.0,
        "metric_acc": 1.0,
        "metric_comp": 1.0,
        "metric_nc": 1.0,
        "trajectory_ate_sim3": 1.0,
        "trajectory_rpe_translation": 1.0,
        "trajectory_rpe_rotation_deg": 1.0,
        "trajectory_log_scale_drift": 1.0,
        "trajectory_global_log_scale_error": 1.0,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
        "local_gate_confidence_error_correlation": -0.20,
        "local_gate_high_minus_low_error": -0.05,
        "local_gate_high_confidence_error": 0.20,
        "local_gate_count": 100.0,
    }
    return metrics


def test_selects_reliability_improvement_that_preserves_geometry() -> None:
    global_baseline = _metrics()
    parent = _metrics()
    candidate = _metrics()
    candidate["raw_acc"] = 0.97
    candidate["raw_comp"] = 0.999
    candidate["metric_acc"] = 0.99
    candidate["local_gate_confidence_error_correlation"] = -0.24
    candidate["local_gate_high_minus_low_error"] = -0.06
    candidate["local_gate_high_confidence_error"] = 0.19

    selected, records = score_local_confidence_candidates(
        global_baseline, parent, {"good": candidate}
    )

    assert selected == "good"
    assert records[0]["eligible"]


def test_rejects_confidence_gain_with_parent_geometry_regression() -> None:
    global_baseline = _metrics()
    parent = _metrics()
    candidate = _metrics()
    candidate["raw_acc"] = 0.97
    candidate["raw_comp"] = 1.006
    candidate["local_gate_confidence_error_correlation"] = -0.30

    selected, records = score_local_confidence_candidates(
        global_baseline, parent, {"geometry_bad": candidate}
    )

    assert selected is None
    assert not records[0]["geometry_gate_vs_parent"]


def test_rejects_geometry_gain_without_material_reliability_gain() -> None:
    global_baseline = _metrics()
    parent = _metrics()
    candidate = _metrics()
    candidate["raw_acc"] = 0.97
    candidate["raw_comp"] = 0.999
    candidate["local_gate_confidence_error_correlation"] = -0.205
    candidate["local_gate_high_minus_low_error"] = -0.051

    selected, records = score_local_confidence_candidates(
        global_baseline, parent, {"confidence_flat": candidate}
    )

    assert selected is None
    assert not records[0]["reliability_material_improvement"]


def test_parent_metrics_weights_provenance_is_enforced(tmp_path) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text("{}", encoding="utf-8")
    expected = tmp_path / "expected.safetensors"
    expected.write_bytes(b"")
    (tmp_path / "other.safetensors").write_bytes(b"")
    (tmp_path / "run_config.json").write_text(
        json.dumps({"weights": str(tmp_path / "other.safetensors")}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="do not match"):
        verify_metrics_weights(metrics, expected)
