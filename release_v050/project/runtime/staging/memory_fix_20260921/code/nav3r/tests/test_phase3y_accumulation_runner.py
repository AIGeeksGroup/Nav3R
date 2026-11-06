from pathlib import Path


def test_phase3_optimization_supports_explicit_gradient_accumulation() -> None:
    source = Path("scripts/run_phase3_optimization.sh").read_text(encoding="utf-8")
    assert 'PHASE3_ACCUMULATE_GRAD_BATCHES:-1' in source
    assert 'trainer.accumulate_grad_batches="${ACCUMULATE_GRAD_BATCHES}"' in source
    assert "must be a positive integer" in source


def test_phase3y_changes_only_effective_batch_exposure_from_phase3x() -> None:
    source = Path("scripts/run_phase3y_accum2_global.sh").read_text(encoding="utf-8")
    assert "TRAIN_BATCHES=1000" in source
    assert "ACCUMULATE=2" in source
    assert "EXPECTED_UPDATES=500" in source
    assert "PHASE3N_COVERAGE_WEIGHT=0.10" in source
    assert "PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50" in source
    assert "PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10" in source
    assert "PHASE3N_SURFACE_NORMAL_WEIGHT=0.05" in source
    assert "PHASE3N_ANTI_FORGETTING_WEIGHT=500.0" in source
    assert "PHASE3N_LEARNING_RATE=5e-6" in source
    assert "PHASE3N_FREEZE_MODE=hint_camera_depth_no_local" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source


def test_phase3y_requires_complete_rejected_phase3x_before_launch() -> None:
    source = Path("scripts/run_phase3y_accum2_global.sh").read_text(encoding="utf-8")
    assert 'payload.get("all_seeds_eligible") is not False' in source
    assert 'int(payload.get("seed_count", 0)) != 3' in source
    assert 'records["123"].get("eligible") is not False' in source
    assert 'payload.get("test_set_used_for_selection") is not False' in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert '"${BASH_SOURCE[0]}"' in source
    assert '"${PHASE3X_REPORT}"' in source
    assert "Phase3y core manifest omits" in source


def test_phase3y_verifies_full_optimizer_update_horizon() -> None:
    source = Path("scripts/run_phase3y_accum2_global.sh").read_text(encoding="utf-8")
    assert '"trainer.limit_train_batches"' in source
    assert '"trainer.accumulate_grad_batches"' in source
    assert "expected_grid = set(range(checkpoint_interval" in source
    assert "set(steps) != expected_grid" in source
    assert "model.scheduler_preserve_group_ratios" in source
    assert '"hint_camera_depth_no_local"' in source
