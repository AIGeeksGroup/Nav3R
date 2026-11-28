from pathlib import Path


def _source() -> str:
    return Path(
        "scripts/run_phase3aj_patch_mean_local_confidence_multiseed.sh"
    ).read_text(encoding="utf-8")


def test_phase3aj_is_a_single_factor_patch_mean_target_experiment() -> None:
    source = _source()

    assert 'GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"' in source
    assert 'VARIANT="phase3aj_patch_mean_local_confidence"' in source
    assert 'CALIBRATION_TARGET_AGGREGATION="patch_mean_error"' in source
    assert 'PHASE3_LOCAL_GATE_TARGET_AGGREGATION="${CALIBRATION_TARGET_AGGREGATION}"' in source
    assert "STEPS=100" in source
    assert "INTERVAL=25" in source
    assert "LEARNING_RATE=1e-4" in source
    assert "CALIBRATION_WEIGHT=0.05" in source
    assert "RELIABILITY_SCALE=0.10" in source
    assert "PHASE3_FREEZE_MODE=local_hint_gate" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source


def test_phase3aj_keeps_strict_selection_and_test_isolation() -> None:
    source = _source()

    assert "train_seed 42" in source
    assert "for seed in 123 777" in source
    assert "complete_no_candidate seed=42" in source
    assert "select_input_camera_local_confidence.py" in source
    assert "summarize_input_camera_local_confidence_multiseed.py" in source
    assert "--calibration-target-aggregation" in source
    assert "hm3d_nav3r_v1_val.txt" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    assert "for calibration" not in source
    assert "for reliability" not in source


def test_phase3_training_wires_explicit_target_aggregation() -> None:
    runner = Path("scripts/run_phase3_optimization.sh").read_text(encoding="utf-8")
    config = Path("configs/experiment/nav3r/nav3r.yaml").read_text(encoding="utf-8")

    assert (
        'LOCAL_GATE_TARGET_AGGREGATION="${PHASE3_LOCAL_GATE_TARGET_AGGREGATION:-mean_pixel_reliability}"'
        in runner
    )
    assert (
        'model.nav3r_local_gate_target_aggregation="${LOCAL_GATE_TARGET_AGGREGATION}"'
        in runner
    )
    assert "nav3r_local_gate_target_aggregation: mean_pixel_reliability" in config
