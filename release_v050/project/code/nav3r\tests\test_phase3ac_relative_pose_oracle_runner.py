from pathlib import Path


def test_phase3ac_runner_is_gauge_only_validation_diagnostic() -> None:
    source = Path("scripts/run_phase3ac_relative_input_pose_oracle.sh").read_text(
        encoding="utf-8"
    )
    assert "phase3ab_coordinate_gauge_audit.json" in source
    assert "val_phase3ab_step350_predicted_repeat/HM3D/metrics.json" in source
    assert "complete_invalid_coordinate_gauge" in source
    assert "supplied camera coordinate gauge only" in source
    assert "--diagnostic_input_pose_geometry" in source
    assert "hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "--split train" in source
    assert "--no-mvsplat_adaptive_depth" in source
    assert "--max_views 8" in source
    assert "summarize_input_pose_geometry_oracle.py" in source
