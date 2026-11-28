from scripts.summarize_input_camera_multiseed_calibrated import (
    summarize_calibrated,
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
        "geometry_trajectory_ate_sim3": 0.0008,
        "geometry_trajectory_rpe_translation": 0.0010,
        "geometry_trajectory_rpe_rotation_deg": 0.004,
        "geometry_trajectory_log_scale_drift": 0.0007,
        "geometry_trajectory_global_log_scale_error": 0.0006,
    }


def test_calibrated_summary_accepts_measured_clean_float32_pose_floor() -> None:
    baseline = _metrics()
    phase1 = _metrics()
    phase1.update(raw_acc=0.54, raw_comp=0.81, metric_acc=0.44, metric_comp=0.90)
    candidate = dict(phase1)
    candidate.update(raw_acc=0.52, raw_comp=0.80, metric_acc=0.43, metric_comp=0.89)

    report = summarize_calibrated(
        baseline,
        phase1,
        {"42": candidate, "123": candidate, "777": candidate},
    )

    assert report["all_seeds_eligible"]
    assert not report["seeds"]["42"]["system_gate"][
        "precalibration_strict_geometry_gate"
    ]
    assert report["seeds"]["42"]["system_gate"]["geometry_pose_gate"]


def test_calibrated_summary_rejects_meaningful_actual_camera_residual() -> None:
    baseline = _metrics()
    phase1 = _metrics()
    phase1.update(raw_acc=0.54, raw_comp=0.81, metric_acc=0.44, metric_comp=0.90)
    candidate = dict(phase1)
    candidate.update(raw_acc=0.52, raw_comp=0.80, metric_acc=0.43, metric_comp=0.89)
    candidate["geometry_trajectory_ate_sim3"] = 0.05

    report = summarize_calibrated(
        baseline,
        phase1,
        {"42": candidate, "123": candidate, "777": candidate},
    )

    assert not report["all_seeds_eligible"]
    assert not report["seeds"]["42"]["system_gate"]["geometry_pose_gate"]
