from pathlib import Path


def _source() -> str:
    return Path("scripts/run_phase3y_selected_multiseed.sh").read_text(encoding="utf-8")


def test_phase3y_multiseed_requires_an_eligible_seed42_selection() -> None:
    source = _source()
    assert 'policy.get("test_set_used_for_selection") is not False' in source
    assert 'policy.get("require_metric_anchored") is not True' in source
    assert "minimum_raw_accuracy_or_completeness_improvement" in source
    assert 'record.get("eligible") is not True' in source
    assert "selected_step % CHECKPOINT_INTERVAL" in source


def test_phase3y_multiseed_reproduces_the_exact_low_variance_schedule() -> None:
    source = _source()
    assert "TRAIN_BATCHES=1000" in source
    assert "ACCUMULATE=2" in source
    assert "EXPECTED_UPDATES=500" in source
    assert "CHECKPOINT_INTERVAL=50" in source
    assert "PHASE3_ACCUMULATE_GRAD_BATCHES" in source
    assert "PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true" in source
    assert "PHASE3_FREEZE_MODE=hint_camera_depth_no_local" in source
    assert "Phase3y checkpoint grid mismatch" in source


def test_phase3y_multiseed_checks_manifest_and_distinct_seed_report() -> None:
    source = _source()
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert '"${BASH_SOURCE[0]}"' in source
    assert "Phase3y multi-seed core manifest omits" in source
    assert "Phase3y core manifest omits selected artifact" in source
    assert "Selected seed42 metrics differ from selection report" in source
    assert "Selected seed42 metrics belong to different weights" in source
    assert "Phase3y selection baseline differs from the frozen baseline" in source
    assert "--required-seed 42 --required-seed 123 --required-seed 777" in source
    assert "scripts/summarize_phase3_multiseed.py" in source
    assert "PHASE3Y_SELECTED_MULTISEED_COMPLETE" in source


def test_phase3y_multiseed_evaluates_only_the_seed42_selected_step() -> None:
    source = _source()
    assert 'checkpoint_for_step "${run_name}" "${selected_step}"' in source
    assert 'val_${run_name}_step${selected_step}' in source
    assert "for seed in 42 123 777" in source
    assert "--no_save_artifacts" in source
