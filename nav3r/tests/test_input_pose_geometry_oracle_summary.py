import copy

import pytest

from scripts.summarize_input_pose_geometry_oracle import summarize


def _metrics(source: str) -> dict:
    mean = {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "raw_nc": 0.5,
        "metric_acc": 2.0,
        "metric_comp": 2.0,
        "metric_nc": 0.5,
        "trajectory_ate_sim3": 1.0,
        "trajectory_rpe_translation": 1.0,
        "trajectory_rpe_rotation_deg": 1.0,
        "trajectory_log_scale_drift": 1.0,
        "trajectory_global_log_scale_error": 1.0,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
    }
    return {
        "geometry_pose_source": source,
        "scenes": [{"scene_id": "scene-a"}],
        "mean": mean,
    }


def test_oracle_summary_detects_pose_dominant_improvement() -> None:
    predicted = _metrics("stream3r_predicted")
    oracle = copy.deepcopy(_metrics("supplied_diagnostic"))
    oracle["mean"].update(
        raw_acc=0.9,
        raw_comp=0.95,
        raw_nc=0.55,
        metric_acc=1.8,
        metric_comp=1.9,
        metric_nc=0.55,
    )
    report = summarize(predicted, oracle)
    assert report["pose_is_dominant_geometry_blocker"] is True
    assert report["relative_improvement"]["raw_acc"] == pytest.approx(0.1)
    assert report["model_depth_metric_max_absolute_difference"] == 0.0


def test_oracle_summary_rejects_model_metric_change() -> None:
    predicted = _metrics("stream3r_predicted")
    oracle = copy.deepcopy(_metrics("supplied_diagnostic"))
    oracle["mean"]["depth_scale_consistency"] = 1.1
    with pytest.raises(ValueError, match="changed model/depth metrics"):
        summarize(predicted, oracle)
