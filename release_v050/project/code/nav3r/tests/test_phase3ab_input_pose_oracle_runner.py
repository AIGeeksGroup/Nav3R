from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_phase3ab_input_pose_oracle.sh"


def test_phase3ab_is_validation_only_and_changes_only_geometry_pose_source() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "configs/data_splits/hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "--diagnostic_input_pose_geometry" in source
    assert "--authoritative \"${AUTHORITATIVE}\"" in source
    assert "--tolerance 0" in source
    assert "phase3aa_bidirectional_accum2_global_seed42_n1000_step350" in source
    assert "scripts/summarize_input_pose_geometry_oracle.py" in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source


def test_phase3ab_preserves_the_fixed_reconstruction_eval_controls() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    for control in (
        "--max_views 8",
        "--prior_source mvsplat",
        "--mvsplat_near 0.5",
        "--mvsplat_far 20.0",
        "--point_outlier_quantile 0.99",
        "--in_chans 6",
        "--hint_confidence_mode mask_confidence",
        "--local_hint_fusion",
        "--local_hint_hidden_dim 64",
        "--no-mvsplat_adaptive_depth",
        "--no_save_artifacts",
    ):
        assert control in source
