from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_phase3z_normal075_accum2_global.sh"


def test_phase3z_changes_only_the_surface_normal_control() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert 'SURFACE_NORMAL_WEIGHT=0.075' in source
    assert 'PHASE3N_SURFACE_NORMAL_WEIGHT="${SURFACE_NORMAL_WEIGHT}"' in source
    assert "PHASE3N_COVERAGE_WEIGHT=0.10" in source
    assert "PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50" in source
    assert "PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10" in source
    assert "PHASE3N_ANTI_FORGETTING_WEIGHT=500.0" in source
    assert "PHASE3N_LEARNING_RATE=5e-6" in source
    assert "PHASE3_CAMERA_LR_MULTIPLIER=0.30" in source


def test_phase3z_preserves_longrun_and_variance_controls() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "TRAIN_BATCHES=1000" in source
    assert "ACCUMULATE=2" in source
    assert "EXPECTED_UPDATES=500" in source
    assert "CHECKPOINT_INTERVAL=50" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source
    assert "PHASE3_DETERMINISTIC=true" in source
    assert "PHASE3N_FREEZE_MODE=hint_camera_depth_no_local" in source
    assert 'expected_grid = set(range(checkpoint_interval, expected_updates + 1, checkpoint_interval))' in source


def test_phase3z_requires_rejected_phase3y_and_frozen_diagnosis() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "Phase3z requires a completed Phase3y report with no candidate" in source
    assert "Phase3y report does not contain the complete rejected checkpoint grid" in source
    assert "Diagnosis does not authorize the exact 0.05 to 0.075 change" in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert '"${BASH_SOURCE[0]}"' in source
    assert '"${PHASE3Y_REPORT}"' in source
    assert '"${DIAGNOSIS}"' in source
    assert "test_set_used_for_selection" in source
