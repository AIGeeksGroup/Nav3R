from pathlib import Path


def test_phase3t_transition_requires_accepted_provenance_complete_phase3w() -> None:
    source = Path("scripts/run_phase3t_from_phase3w.sh").read_text(encoding="utf-8")
    assert "all_seeds_eligible" in source
    assert "eligible_seed_count" in source
    assert 'required = {"42", "123", "777"}' in source
    assert "all_seeds_must_pass_geometry_and_reliability" in source
    assert "unique_weight_artifact_count" in source
    assert "unique_parent_weight_artifact_count" in source
    assert "metrics_sha256" in source
    assert "run_config_sha256" in source
    assert "weights_sha256" in source
    assert "test_set_used_for_selection" in source
    assert "require_metric_anchored" in source


def test_phase3t_transition_uses_only_the_frozen_robustness_runner() -> None:
    source = Path("scripts/run_phase3t_from_phase3w.sh").read_text(encoding="utf-8")
    assert (
        'ROBUSTNESS_RUNNER="scripts/immutable/'
        'run_phase3t_empirical_pose_robustness_3cd82cd5.sh"'
    ) in source
    assert 'sha256sum --check --strict "${CORE_MANIFEST}"' in source
    assert 'bash "${ROBUSTNESS_RUNNER}"' in source
    assert "PHASE3T_FROM_PHASE3W_COMPLETE" in source
