import copy

import pytest

from scripts.summarize_camera_component_ablation import summarize


def _payload(source: str) -> dict:
    return {
        "geometry_pose_source": source,
        "scenes": [{"scene_id": "scene-a"}],
        "mean": {
            "raw_acc": 1.0,
            "raw_comp": 1.0,
            "raw_nc": 0.5,
            "metric_acc": 2.0,
            "metric_comp": 2.0,
            "metric_nc": 0.5,
            "trajectory_ate_sim3": 2.0,
            "trajectory_rpe_translation": 2.0,
            "trajectory_rpe_rotation_deg": 70.0,
            "trajectory_log_scale_drift": 2.5,
            "trajectory_global_log_scale_error": 0.5,
            "depth_scale_consistency": 0.06,
            "depth_global_log_scale_error": 0.8,
        },
    }


def _four() -> dict[str, dict]:
    predicted = _payload("stream3r_predicted")
    pose = _payload("supplied_extrinsics_diagnostic")
    pose["mean"].update(
        raw_acc=0.70,
        raw_comp=0.80,
        raw_nc=0.52,
        metric_acc=0.90,
        metric_comp=1.00,
        metric_nc=0.53,
    )
    intrinsics = _payload("supplied_intrinsics_diagnostic")
    intrinsics["mean"].update(
        raw_acc=0.98,
        raw_comp=0.99,
        raw_nc=0.50,
        metric_acc=1.96,
        metric_comp=1.98,
        metric_nc=0.50,
    )
    both = _payload("supplied_diagnostic")
    both["mean"].update(
        raw_acc=0.66,
        raw_comp=0.76,
        raw_nc=0.53,
        metric_acc=0.84,
        metric_comp=0.92,
        metric_nc=0.54,
    )
    return {
        "predicted": predicted,
        "supplied_extrinsics": pose,
        "supplied_intrinsics": intrinsics,
        "supplied_both": both,
    }


def test_component_summary_attributes_gain_and_selects_both() -> None:
    report = summarize(_four())
    assert report["extrinsics_explain_at_least_75_percent_of_each_distance_gain"] is True
    assert report["supplied_intrinsics_add_material_value"] is True
    assert report["selected_production_camera_policy"] == "supplied_both"
    assert report["model_depth_metric_max_absolute_difference"] == 0.0


def test_component_summary_rejects_changed_model_metric() -> None:
    payloads = _four()
    payloads = copy.deepcopy(payloads)
    payloads["supplied_intrinsics"]["mean"]["depth_scale_consistency"] += 1e-3
    with pytest.raises(ValueError, match="changed model/depth"):
        summarize(payloads)
