from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_phase3an_pose_uncertainty_local_confidence_seed42.sh"
SUMMARY = ROOT / "scripts" / "summarize_phase3al_trajectory_local_confidence.py"


def test_phase3an_stage_b_requires_stage_a_and_preserves_fixed_design() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'stage_a.get("accepted") is not True' in source
    assert "PHASE3_STEPS=100" in source
    assert "PHASE3_CHECKPOINT_INTERVAL=100" in source
    assert "PHASE3_FREEZE_MODE=local_hint_gate" in source
    assert "PHASE3_POSE_RESIDUAL_SAMPLING=trajectory" in source
    assert "PHASE3_POSE_UNCERTAINTY_FUSION=true" in source
    assert "PHASE3_LEARNING_RATE=1e-4" in source
    assert "--stage-a" in source
    assert "--pose-uncertainty-policy" in source
    assert "for noise_seed in 20260721 20260722 20260723" in source
    assert "checkpoint_for_step100" in source
    assert "hm3d_nav3r_v1_test" not in source
    assert "--split test" not in source


def test_phase3an_stage_b_uses_identical_uncertainty_calibration_for_train_and_eval() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert source.count("0.626469722201914") >= 3
    assert source.count("16.9579819781286") >= 3
    assert source.count("0.2") >= 3
    assert "--pose_uncertainty_local_fusion" in source


def test_phase3an_summary_cannot_promote_without_the_explicit_signal_contract() -> None:
    source = SUMMARY.read_text(encoding="utf-8")

    assert 'parser.add_argument("--stage-a"' in source
    assert 'parser.add_argument("--pose-uncertainty-policy"' in source
    assert 'stage_a.get("accepted") is True' in source
    for key in (
        "pose_uncertainty_local_fusion",
        "pose_uncertainty_translation_reference",
        "pose_uncertainty_rotation_reference_deg",
        "pose_uncertainty_min_scale",
        "pose_hint_reliability_mean",
        "pose_hint_reliability_min",
        "pose_hint_reliability_max",
    ):
        assert key in source
    assert "and phase3an_contract_passed" in source
