from pathlib import Path


def test_phase3ad_runner_is_exact_two_component_ablation() -> None:
    source = Path("scripts/run_phase3ad_camera_component_ablation.sh").read_text(
        encoding="utf-8"
    )
    assert source.count("--diagnostic_camera_component") == 2
    assert "--diagnostic_camera_component supplied_extrinsics" in source
    assert "--diagnostic_camera_component supplied_intrinsics" in source
    assert "phase3ac_step350_relative_input_pose_oracle.json" in source
    assert "pose_is_dominant_geometry_blocker" in source
    assert "phase3ab_postdiagnostic_decision_policy.json" in source
    assert "summarize_camera_component_ablation.py" in source
    assert "hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "--split train" in source
    assert "--max_views 8" in source
    assert "--no-mvsplat_adaptive_depth" in source
