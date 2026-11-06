from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run_phase3x_selected_multiseed.sh"


def test_phase3x_replication_preserves_seed42_training_contract() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'VARIANT="phase3x_ratio_preserved_global"' in source
    assert "STEPS=500" in source
    assert "REPLICATION_SEEDS=(123 777)" in source
    assert "PHASE3_COVERAGE_WEIGHT=0.10" in source
    assert "PHASE3_COVERAGE_NORMALIZATION=origin_scale" in source
    assert "PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50" in source
    assert "PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10" in source
    assert "PHASE3_SURFACE_NORMAL_WEIGHT=0.05" in source
    assert "PHASE3_ANTI_FORGETTING_WEIGHT=500.0" in source
    assert "PHASE3_ANTI_FORGETTING_MODE=relative_rms" in source
    assert "PHASE3_CAMERA_LR_MULTIPLIER=0.30" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source
    assert "PHASE3_FREEZE_MODE=hint_camera_depth_no_local" in source


def test_phase3x_replication_enforces_selection_and_provenance_gates() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "20260722_phase3x_core.sha256" in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert 'record is None or not record.get("eligible")' in source
    assert 'policy.get("test_set_used_for_selection") is not False' in source
    assert "--require-metric-anchored" in source
    assert source.count("--required-seed") == 3
    assert '--required-seed 42' in source
    assert '--required-seed 123' in source
    assert '--required-seed 777' in source


def test_phase3x_replication_requires_full_horizon_and_selected_checkpoint() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'checkpoint_for_step "${run_name}" "${STEPS}"' in source
    assert 'checkpoint_for_step "${run_name}" "${selected_step}"' in source
    assert "verify_training_config" in source
    assert "Phase3x config mismatch" in source
