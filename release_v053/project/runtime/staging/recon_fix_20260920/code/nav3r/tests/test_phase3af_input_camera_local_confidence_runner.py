from pathlib import Path


def test_phase3af_is_fixed_two_stage_multiseed_local_confidence() -> None:
    source = Path(
        "scripts/run_phase3af_input_camera_local_confidence_multiseed.sh"
    ).read_text(encoding="utf-8")

    assert 'GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"' in source
    assert 'VARIANT="phase3af_input_camera_local_confidence"' in source
    assert "STEPS=100" in source
    assert "INTERVAL=25" in source
    assert "PHASE3_FREEZE_MODE=local_hint_gate" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source
    assert "train_seed 42" in source
    assert "for seed in 123 777" in source
    assert "complete_no_candidate seed=42" in source
    assert "--geometry_camera_policy" in source
    assert '"${CAMERA_POLICY}"' in source
    assert "select_input_camera_local_confidence.py" in source
    assert "summarize_input_camera_local_confidence_multiseed.py" in source
    assert "hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "official_test_set_used" in source


def test_phase3af_never_sweeps_local_gate_hyperparameters() -> None:
    source = Path(
        "scripts/run_phase3af_input_camera_local_confidence_multiseed.sh"
    ).read_text(encoding="utf-8")

    assert "LEARNING_RATE=1e-4" in source
    assert "CALIBRATION_WEIGHT=0.05" in source
    assert "RELIABILITY_SCALE=0.10" in source
    assert "for learning_rate" not in source
    assert "for calibration" not in source
    assert "for reliability" not in source
