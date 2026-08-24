from scripts.select_input_camera_local_confidence import (
    score_input_camera_local_confidence,
)


def _metrics() -> dict[str, float]:
    return {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "raw_nc": 0.6,
        "metric_acc": 1.0,
        "metric_comp": 1.0,
        "metric_nc": 0.6,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
        "geometry_trajectory_ate_sim3": 0.0,
        "geometry_trajectory_rpe_translation": 0.0,
        "geometry_trajectory_rpe_rotation_deg": 0.0,
        "geometry_trajectory_log_scale_drift": 0.0,
        "geometry_trajectory_global_log_scale_error": 0.0,
        "trajectory_ate_sim3": 100.0,
        "trajectory_rpe_translation": 100.0,
        "trajectory_rpe_rotation_deg": 100.0,
        "trajectory_log_scale_drift": 100.0,
        "trajectory_global_log_scale_error": 100.0,
        "local_gate_confidence_error_correlation": 0.20,
        "local_gate_high_minus_low_error": 0.20,
        "local_gate_high_confidence_error": 0.50,
        "local_gate_count": 100.0,
    }


def _parent_and_candidate() -> tuple[dict[str, float], dict[str, float]]:
    parent = _metrics()
    parent.update(raw_acc=0.98, metric_acc=0.99, depth_scale_consistency=0.90)
    candidate = dict(parent)
    candidate.update(
        raw_acc=0.97,
        metric_acc=0.985,
        depth_scale_consistency=0.89,
        local_gate_confidence_error_correlation=0.17,
        local_gate_high_minus_low_error=0.19,
        local_gate_high_confidence_error=0.49,
    )
    return parent, candidate


def test_selects_reliable_candidate_and_ignores_legacy_camera_head_pose() -> None:
    baseline = _metrics()
    parent, candidate = _parent_and_candidate()
    candidate["trajectory_ate_sim3"] = 1000.0

    selected, records = score_input_camera_local_confidence(
        baseline, parent, {"step25": candidate}
    )

    assert selected == "step25"
    assert records[0]["eligible"]
    assert records[0]["actual_geometry_pose_gate"]


def test_rejects_actual_geometry_pose_failure() -> None:
    baseline = _metrics()
    parent, candidate = _parent_and_candidate()
    candidate["geometry_trajectory_ate_sim3"] = 0.1

    selected, records = score_input_camera_local_confidence(
        baseline, parent, {"step25": candidate}
    )

    assert selected is None
    assert not records[0]["actual_geometry_pose_gate"]


def test_rejects_parent_depth_regression() -> None:
    baseline = _metrics()
    parent, candidate = _parent_and_candidate()
    candidate["depth_scale_consistency"] = parent["depth_scale_consistency"] * 1.06

    selected, records = score_input_camera_local_confidence(
        baseline, parent, {"step25": candidate}
    )

    assert selected is None
    assert not records[0]["parent_depth_gate"]


def test_rejects_no_material_reliability_improvement() -> None:
    baseline = _metrics()
    parent, candidate = _parent_and_candidate()
    candidate["local_gate_confidence_error_correlation"] = 0.195
    candidate["local_gate_high_minus_low_error"] = 0.198

    selected, records = score_input_camera_local_confidence(
        baseline, parent, {"step25": candidate}
    )

    assert selected is None
    assert not records[0]["reliability_material_improvement"]
