import pytest

from scripts.select_phase3_candidate import score_candidates


def _metrics(multiplier: float = 1.0) -> dict:
    return {
        "raw_acc": 1.0 * multiplier,
        "raw_comp": 1.0 * multiplier,
        "raw_nc": 0.5,
        "trajectory_ate_sim3": 1.0 * multiplier,
        "trajectory_rpe_translation": 1.0 * multiplier,
        "trajectory_rpe_rotation_deg": 1.0 * multiplier,
        "trajectory_log_scale_drift": 1.0 * multiplier,
        "trajectory_global_log_scale_error": 1.0 * multiplier,
        "depth_scale_consistency": 1.0 * multiplier,
        "depth_global_log_scale_error": 1.0 * multiplier,
    }


def test_phase3_selection_rejects_raw_or_consistency_regression() -> None:
    baseline = _metrics()
    raw_bad = _metrics(0.9)
    raw_bad["raw_acc"] = 1.02
    consistency_bad = _metrics(0.9)
    for key in (
        "trajectory_ate_sim3",
        "trajectory_rpe_translation",
        "trajectory_rpe_rotation_deg",
        "trajectory_log_scale_drift",
        "trajectory_global_log_scale_error",
        "depth_scale_consistency",
        "depth_global_log_scale_error",
    ):
        consistency_bad[key] = 1.1
    good = _metrics(0.98)
    selected, records = score_candidates(
        baseline,
        {"raw_bad": raw_bad, "consistency_bad": consistency_bad, "good": good},
        raw_tolerance=0.005,
    )
    assert selected == "good"
    eligibility = {record["name"]: record["eligible"] for record in records}
    assert eligibility == {"consistency_bad": False, "good": True, "raw_bad": False}


def test_phase3_selection_rejects_nc_scale_drift_and_tiny_improvement() -> None:
    baseline = _metrics()
    nc_bad = _metrics(0.97)
    nc_bad["raw_nc"] = 0.48
    scale_bad = _metrics(0.97)
    scale_bad["trajectory_log_scale_drift"] = 1.06
    tiny = _metrics(0.995)
    good = _metrics(0.97)

    selected, records = score_candidates(
        baseline,
        {"nc_bad": nc_bad, "scale_bad": scale_bad, "tiny": tiny, "good": good},
        raw_tolerance=0.005,
    )

    assert selected == "good"
    eligibility = {record["name"]: record["eligible"] for record in records}
    assert eligibility == {
        "good": True,
        "nc_bad": False,
        "scale_bad": False,
        "tiny": False,
    }


def test_metric_anchored_gate_rejects_hidden_scale_regression() -> None:
    baseline = _metrics()
    baseline.update(metric_acc=1.0, metric_comp=1.0, metric_nc=1.0)
    candidate = _metrics(0.97)
    candidate.update(metric_acc=1.02, metric_comp=1.0, metric_nc=1.0)

    selected, records = score_candidates(
        baseline,
        {"hidden_scale_failure": candidate},
        raw_tolerance=0.005,
        require_metric_anchored=True,
    )

    assert selected is None
    assert not records[0]["metric_anchored_gate"]
    assert not records[0]["eligible"]


def test_metric_anchored_gate_requires_new_fields() -> None:
    with pytest.raises(ValueError, match="Baseline is missing"):
        score_candidates(
            _metrics(),
            {"candidate": _metrics(0.97)},
            raw_tolerance=0.005,
            require_metric_anchored=True,
        )
