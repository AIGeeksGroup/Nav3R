from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_phase3aa_bidirectional_accum2_global.sh"


def test_phase3aa_changes_only_coverage_direction_from_phase3y() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "COVERAGE_DIRECTION=bidirectional" in source
    assert 'PHASE3N_COVERAGE_DIRECTION="${COVERAGE_DIRECTION}"' in source
    assert "SURFACE_NORMAL_WEIGHT=0.05" in source
    assert "PHASE3N_COVERAGE_WEIGHT=0.10" in source
    assert "PHASE3N_COVERAGE_NORMALIZATION=origin_scale" in source
    assert "PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50" in source
    assert "PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10" in source
    assert "PHASE3N_ANTI_FORGETTING_WEIGHT=500.0" in source
    assert "PHASE3N_LEARNING_RATE=5e-6" in source
    assert "PHASE3_CAMERA_LR_MULTIPLIER=0.30" in source


def test_phase3aa_preserves_longrun_and_variance_controls() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "TRAIN_BATCHES=1000" in source
    assert "ACCUMULATE=2" in source
    assert "EXPECTED_UPDATES=500" in source
    assert "CHECKPOINT_INTERVAL=50" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source
    assert "PHASE3_DETERMINISTIC=true" in source
    assert "PHASE3N_FREEZE_MODE=hint_camera_depth_no_local" in source


def test_phase3aa_requires_complete_rejected_grid_and_alignment_diagnosis() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "does not contain the complete rejected checkpoint grid" in source
    assert "scalar_normal_weight_trades_away_raw_accuracy_without_gate_pass" in source
    assert "matched_checkpoint_steps" in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert '"${PHASE3Y_REPORT}"' in source
    assert '"${PHASE3Z_REPORT}"' in source
    assert '"${DIAGNOSIS}"' in source
    assert "test_set_used_for_selection" in source
