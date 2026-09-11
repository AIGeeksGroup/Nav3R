from pathlib import Path

import numpy as np

from scripts.plan_zplusm_geometry_windows import plan_windows


ROOT = Path(__file__).resolve().parents[2]


def _pose(x: float) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = x
    return pose


def test_geometry_window_plan_splits_large_camera_jump_without_labels() -> None:
    poses = np.stack([_pose(x) for x in (0.0, 0.2, 0.4, 0.6, 2.0, 2.2, 2.4)])
    windows, metadata = plan_windows(
        poses, window_size=3, stride=2, max_step_m=0.75
    )

    assert windows == [[0, 1, 2], [1, 2, 3], [4, 5, 6]]
    assert metadata["uses_navigation_labels_or_metrics"] is False
    assert len(metadata["segments"]) == 2


def test_four_gpu_panel_uses_new_roots_and_requires_smoke() -> None:
    script = (ROOT / "scripts/run_ptv3_multiwindow_token_panel_h800.sh").read_text()

    assert "reconstructed_hm3d_multiwindow_131072_17train" in script
    assert "reconstructed_hm3d_multiwindow_131072_5val" in script
    assert "PTV3_MULTIWINDOW_TRAIN_ROOT" in script
    assert "PTV3_MULTIWINDOW_BATCH_STATUS" in script
    assert "multiwindow_baseline_invariance_gate_passed" in script
    assert "for tokens in 64 128 256 512" in script
    assert "PTV3_OPT_SKIP_SMOKE_GATE=1" in script
    assert "for pid in \"${pids[@]}\"; do wait \"$pid\"; done" in script

    formal = (
        ROOT / "scripts/run_ptv3_multiwindow_formal_panel_h800.sh"
    ).read_text()
    assert 'run_trial "${names[0]}" 0 42 full' in formal
    assert 'run_trial "${names[3]}" 3 42 no_point_signal' in formal
    assert 'wait "$p0" "$p1" "$p2" "$p3"' in formal
    assert 'run_trial "${names[4]}" 3 42 shuffled_positions' in formal
    assert "mean_joint_gain_ge_0.05" in formal
    assert "PTV3_MULTIWINDOW_VALIDATION_ROOT" in formal


def test_multiwindow_calibration_keeps_reference_depth_out_of_training() -> None:
    runner = (ROOT / "scripts/run_zplusm_multiwindow_one_h800.sh").read_text()

    assert "--prior-source none" in runner
    assert "--frame-selection explicit" in runner
    assert "--minimum-view-support 2" in runner
    assert "--drop-confidence-floor" in runner
    assert "--max-points 32768" in runner


def test_multiwindow_finalizer_preserves_navigation_reference_frame() -> None:
    finalizer = (
        ROOT / "scripts/finalize_zplusm_multiwindow_scene.py"
    ).read_text()
    selector = (
        ROOT / "scripts/select_ptv3_fixed_reference_camera.py"
    ).read_text()

    assert '"--canonical-reference"' in finalizer
    assert 'base_root / args.scene_id / "fixed_reference.json"' in finalizer
    assert 'camera_pose_source = "canonical_verified_reference"' in selector
    assert '"canonical_reference_sha256"' in selector

    batch_fix = (
        ROOT / "scripts/run_ptv3_multiwindow_canonical_reference_fix_h800.sh"
    ).read_text()
    assert "reconstructed_hm3d_multiwindow_131072_canonicalref_17train" in batch_fix
    assert "all_reference_poses_bitwise_equal" in batch_fix
    assert "baseline_coordinate_frame_changed" in batch_fix

    preflight = (
        ROOT / "scripts/finalize_ptv3_corrected_reconstruction_interfaces_h800.sh"
    ).read_text()
    assert "canonical_reference_valid_if_used" in preflight
    assert 'reference.get("canonical_reference_sha256") == sha(canonical_path)' in preflight
