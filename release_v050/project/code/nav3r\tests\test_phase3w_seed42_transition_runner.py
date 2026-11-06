from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "run_phase3w_seed42_from_phase3x.sh"


def test_transition_requires_accepted_exact_three_seed_global_report() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'required = {"42", "123", "777"}' in source
    assert 'payload.get("all_seeds_eligible") is not True' in source
    assert 'payload.get("test_set_used_for_selection") is not False' in source
    assert 'payload.get("require_metric_anchored") is not True' in source


def test_transition_verifies_seed42_metrics_and_weights_provenance() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'payload["seed_metric_paths"]["42"]' in source
    assert 'payload["seed_artifact_provenance"]["42"]' in source
    assert 'record["metrics_sha256"]' in source
    assert 'record["weights_sha256"]' in source
    assert "metrics do not resolve to declared weights" in source


def test_transition_freezes_core_and_trains_only_through_local_runner() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "20260722_phase3w_seed42_core.sha256" in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert "run_phase3w_local_confidence_refinement_a93106b1.sh" in source
    assert 'PHASE3W_PARENT_WEIGHTS="${PARENT_WEIGHTS}"' in source
    assert 'PHASE3W_PARENT_METRICS="${PARENT_METRICS}"' in source
