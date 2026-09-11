import copy

from scripts.summarize_input_camera_multiseed import summarize


def _metrics() -> dict[str, float]:
    return {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "raw_nc": 0.5,
        "metric_acc": 2.0,
        "metric_comp": 2.0,
        "metric_nc": 0.5,
        "depth_scale_consistency": 0.1,
        "depth_global_log_scale_error": 0.2,
        "geometry_trajectory_ate_sim3": 0.0,
        "geometry_trajectory_rpe_translation": 0.0,
        "geometry_trajectory_rpe_rotation_deg": 0.0,
        "geometry_trajectory_log_scale_drift": 0.0,
        "geometry_trajectory_global_log_scale_error": 0.0,
    }


def test_three_seed_input_camera_gate_passes_material_stable_gain() -> None:
    baseline = _metrics()
    phase1 = copy.deepcopy(baseline)
    phase1.update(raw_acc=0.55, raw_comp=0.80, raw_nc=0.65, metric_acc=0.6, metric_comp=0.9, metric_nc=0.65)
    seeds = {}
    for seed, scale in (("42", 0.98), ("123", 0.985), ("777", 0.99)):
        metrics = copy.deepcopy(phase1)
        metrics["raw_acc"] *= scale
        metrics["metric_acc"] *= scale
        seeds[seed] = metrics
    report = summarize(baseline, phase1, seeds)
    assert report["all_seeds_eligible"] is True
    assert report["aggregate_incremental_improvement_at_least_0_5_percent"] is True


def test_one_seed_incremental_regression_rejects_all() -> None:
    baseline = _metrics()
    phase1 = copy.deepcopy(baseline)
    phase1.update(raw_acc=0.55, raw_comp=0.80, raw_nc=0.65, metric_acc=0.6, metric_comp=0.9, metric_nc=0.65)
    seeds = {seed: copy.deepcopy(phase1) for seed in ("42", "123", "777")}
    seeds["123"]["raw_comp"] *= 1.01
    report = summarize(baseline, phase1, seeds)
    assert report["all_seeds_eligible"] is False
    assert report["seeds"]["123"]["same_policy_incremental_gate"]["passed"] is False
