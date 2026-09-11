from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run_phase3w_selected_multiseed.sh"


def test_phase3w_runner_checks_the_real_finite_training_horizon() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'CHECKPOINT_INTERVAL="${PHASE3W_CHECKPOINT_INTERVAL:-25}"' in source
    assert '"trainer.limit_train_batches"' in source
    assert '"trainer.max_epochs"' in source
    assert '"trainer.max_steps"' not in source
    assert 'PHASE3_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}"' in source


def test_phase3w_runner_saves_selected_and_final_checkpoints() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "selected_step % CHECKPOINT_INTERVAL" in source
    assert "STEPS % CHECKPOINT_INTERVAL" in source
    assert 'checkpoint_for_step "${run_name}" "${STEPS}"' in source
    assert 'checkpoint_for_step "${run_name}" "${selected_step}"' in source


def test_phase3w_runner_requires_three_accepted_distinct_global_parents() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'payload.get("all_seeds_eligible") is not True' in source
    assert 'required = {"42", "123", "777"}' in source
    assert "Expected exactly three global parent specifications" in source
    assert 'record.get("weights_path")' in source
    assert 'metrics.get(seed)' in source
    assert source.count("--required-seed") == 3
    assert "summarize_local_confidence_multiseed.py" in source
