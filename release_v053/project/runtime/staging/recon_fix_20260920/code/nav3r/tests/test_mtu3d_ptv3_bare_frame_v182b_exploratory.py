"""Exploratory best-seed admission (NOT confirmatory) of the bare-frame v182b validators.

Contract under test (2026-09-19):
* without ``exploratory=True`` an aggregate / mechanism report marked ``exploratory: true`` is refused
  (exactly as any non-passing aggregate is refused today); confirmatory admission is byte-for-byte the
  round-2 behaviour (see test_mtu3d_ptv3_bare_frame_v182b.py, unchanged);
* with ``exploratory=True`` only the aggregate's EFFICACY direction checks and the mechanism EFFICACY
  gates (net rescue > 0, gain > 0, ci95_low > 0) may fail; every integrity / binding / provenance
  check (record and scene floors, the t>=4 Decision-change limit, PTv3-zero exact baseline, gate and
  source SHA binding, confirmation-scene subset, bare frame, no v132, no fixture) still fails closed;
* both acceptances then carry exploratory_best_seed=true, confirmatory=false and the banner.
"""
from __future__ import annotations

from copy import deepcopy

import pytest

from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (
    V182B_AGGREGATE_EFFICACY_CHECKS,
    V182B_MECHANISM_EXPLORATORY_WAIVED_GATES,
    V182B_MECHANISM_GATES,
    V182B_NOT_CONFIRMATORY_BANNER,
    V183_DEPLOYED_RULE,
    aggregate_integrity_checks,
    check_v182b_aggregate,
    validate_v182b_bare_mechanism_report,
    validate_v182b_bare_training_report,
)
try:  # pytest prepends nav3r/tests (no __init__.py) to sys.path
    from test_mtu3d_ptv3_bare_frame_v182b import (
        LABEL_SHA,
        _bare_aggregate,
        _bare_mechanism,
        _bare_report,
        _binding,
    )
except ImportError:  # pragma: no cover - namespace-package import
    from nav3r.tests.test_mtu3d_ptv3_bare_frame_v182b import (  # type: ignore
        LABEL_SHA,
        _bare_aggregate,
        _bare_mechanism,
        _bare_report,
        _binding,
    )

INTEGRITY_CHECK_NAMES = (
    "all_phase_b_reports_ready",
    "ptv3_zero_exact_baseline_all_seeds",
    "frozen_integrity_all_seeds",
    "dynamic_layer34_audit_all_seeds",
    "onpolicy_labels_all_seeds",
    "phase_a_source_policy_satisfied",
    "no_shared_task_adapter_all_seeds",
    "bare_reference_frame_all_seeds",
    "rollout_policy_frozen_mtu3d_baseline_all_seeds",
    "no_v132_markers_all_seeds",
    "same_online_label_file_all_seeds",
    "same_confirmation_scenes_all_seeds",
    "scene_partition_declared_all_seeds",
    "confirmation_disjoint_from_training_and_selection_all_seeds",
    "formal_hm3d_validation_untouched_all_seeds",
    "controls_unused_for_training_and_selection_all_seeds",
)


def _exploratory_aggregate(*, median_seed=42, selected_seed=777):
    """Aggregate whose efficacy checks FAIL (mean ground gain negative) but whose integrity holds,
    as build_v182b_deployment_provenance.py --exploratory-seed writes it."""
    aggregate = _bare_aggregate()
    checks = {name: True for name in INTEGRITY_CHECK_NAMES}
    checks.update({name: True for name in V182B_AGGREGATE_EFFICACY_CHECKS})
    checks["mean_ground_gain_nonnegative"] = False
    aggregate["checks"] = checks
    aggregate["passed"] = False
    aggregate["predeclared_online_seed_selection"].update(selected_seed=median_seed, selected_adapter_sha256="seed-42-adapter")
    aggregate.update(
        exploratory=True,
        confirmatory=False,
        not_confirmatory_banner=V182B_NOT_CONFIRMATORY_BANNER,
        integrity_checks_passed=True,
        efficacy_checks_passed=False,
        efficacy_checks_failed=["mean_ground_gain_nonnegative"],
        efficacy_checks_waived_exploratory=list(V182B_AGGREGATE_EFFICACY_CHECKS),
        exploratory_selection={
            "selected_by": "exploratory_best_seed",
            "formal_hm3d_validation_used": False,
            "selected_seed": selected_seed,
            "selected_adapter_sha256": "adapter",
            "preregistered_median_seed": median_seed,
            "predeclared_rule_seed": median_seed,
            "predeclared_rule_seed_overridden": True,
            "exploratory_reason": "lead-approved exploratory 66-panel with the best seed",
        },
    )
    return aggregate


def _exploratory_mechanism():
    """Mechanism report whose EFFICACY gates fail (ci95_low < 0) but whose integrity gates hold."""
    mechanism = _bare_mechanism()
    mechanism["predeclared_rule_replays"][V183_DEPLOYED_RULE].update(
        rescue=52, harm=29, net_rescue=23, gain_over_baseline=0.02,
        scene_cluster_bootstrap={"ci95_low": -7.0, "scene_count": 11},
    )
    mechanism.update(
        exploratory=True,
        confirmatory=False,
        not_confirmatory_banner=V182B_NOT_CONFIRMATORY_BANNER,
        exploratory_waived_gates=list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES),
    )
    return mechanism


def _exploratory_binding():
    binding = _binding()
    binding.update(exploratory_best_seed=True, confirmatory=False)
    return binding


# --------------------------------------------------------------------------- aggregate


def test_aggregate_integrity_checks_excludes_only_the_efficacy_checks():
    integrity = aggregate_integrity_checks(_exploratory_aggregate())
    assert set(integrity) == set(INTEGRITY_CHECK_NAMES)
    assert all(integrity.values())
    assert not (set(INTEGRITY_CHECK_NAMES) & set(V182B_AGGREGATE_EFFICACY_CHECKS))


def test_exploratory_aggregate_is_refused_without_the_flag_and_admitted_with_it():
    aggregate = _exploratory_aggregate()
    with pytest.raises(RuntimeError, match="exploratory"):
        check_v182b_aggregate(aggregate)
    # The round-2 confirmatory refusal of a plain non-passing aggregate is unchanged.
    plain = _bare_aggregate()
    plain["passed"] = False
    with pytest.raises(RuntimeError, match="did not pass"):
        check_v182b_aggregate(plain)
    selection = check_v182b_aggregate(aggregate, exploratory=True)
    assert selection["selected_by"] == "exploratory_best_seed"
    assert selection["selected_seed"] == 777 and selection["preregistered_median_seed"] == 42


def test_confirmatory_aggregate_is_refused_under_the_exploratory_flag():
    with pytest.raises(RuntimeError, match="exploratory=true"):
        check_v182b_aggregate(_bare_aggregate(), exploratory=True)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda a: a["checks"].update(ptv3_zero_exact_baseline_all_seeds=False), "integrity check"),
        (lambda a: a["checks"].update(no_v132_markers_all_seeds=False), "integrity check"),
        (lambda a: a["checks"].update(confirmation_disjoint_from_training_and_selection_all_seeds=False), "integrity check"),
        (lambda a: a["checks"].update(same_online_label_file_all_seeds=False), "integrity check"),
        (lambda a: a["checks"].update(frozen_integrity_all_seeds=False), "integrity check"),
        (lambda a: a.update(checks={}), "integrity check"),
        (lambda a: a.update(confirmatory=True), "exploratory=true"),
        (lambda a: a.update(not_confirmatory_banner="fine"), "exploratory=true"),
        (lambda a: a.update(efficacy_checks_waived_exploratory=[]), "waived efficacy checks"),
        (lambda a: a["exploratory_selection"].update(selected_by="median"), "exploratory_selection"),
        (lambda a: a["exploratory_selection"].update(exploratory_reason=" "), "exploratory_selection"),
        (lambda a: a["exploratory_selection"].update(preregistered_median_seed=None), "exploratory_selection"),
        (lambda a: a["exploratory_selection"].update(selected_seed=5), "exploratory_selection"),
        (lambda a: a.pop("exploratory_selection"), "exploratory_selection"),
        (lambda a: a.update(synthetic_fixture=True), "synthetic"),
        (lambda a: a.update(pipeline_smoke_only=True), "synthetic"),
        (lambda a: a.update(rollout_policy="frozen_v175_bounded_source_policy"), "rollout policy"),
        (lambda a: a.update(shared_task_adapter_sha256="ff"), "shared_task_adapter_sha256=null"),
        (lambda a: a.update(confirmation_scenes=[]), "confirmation scenes"),
        (lambda a: a.pop("teacher_label_sha256"), "teacher_label_sha256"),
    ],
)
def test_exploratory_aggregate_fails_closed_on_everything_but_efficacy(mutate, message):
    aggregate = _exploratory_aggregate()
    mutate(aggregate)
    with pytest.raises(RuntimeError, match=message):
        check_v182b_aggregate(aggregate, exploratory=True)


def test_exploratory_aggregate_may_fail_every_efficacy_check():
    aggregate = _exploratory_aggregate()
    for name in V182B_AGGREGATE_EFFICACY_CHECKS:
        aggregate["checks"][name] = False
    aggregate["efficacy_checks_failed"] = sorted(V182B_AGGREGATE_EFFICACY_CHECKS)
    assert check_v182b_aggregate(aggregate, exploratory=True)["selected_seed"] == 777


# --------------------------------------------------------------------------- training report


def test_training_report_exploratory_acceptance_is_labelled():
    report = _bare_report()  # seed 777, adapter "adapter" == the exploratory selection
    aggregate = _exploratory_aggregate()
    with pytest.raises(RuntimeError, match="exploratory"):
        validate_v182b_bare_training_report(report, adapter_sha256="adapter", aggregate=aggregate)
    accepted = validate_v182b_bare_training_report(
        report, adapter_sha256="adapter", aggregate=aggregate, exploratory=True
    )
    assert accepted["exploratory_best_seed"] is True and accepted["confirmatory"] is False
    assert accepted["selected_by"] == "exploratory_best_seed"
    assert accepted["preregistered_median_seed"] == 42 and accepted["seed"] == 777
    assert accepted["aggregate_efficacy_checks_failed"] == ["mean_ground_gain_nonnegative"]
    assert accepted["not_confirmatory_banner"] == V182B_NOT_CONFIRMATORY_BANNER
    assert accepted["pipeline_smoke_only"] is False
    # The confirmatory acceptance dict is unchanged (no exploratory keys).
    confirmatory = validate_v182b_bare_training_report(
        _bare_report(), adapter_sha256="adapter", aggregate=_bare_aggregate()
    )
    assert "exploratory_best_seed" not in confirmatory and "confirmatory" not in confirmatory


def test_training_report_must_be_the_exploratory_seed():
    aggregate = _exploratory_aggregate()
    report = _bare_report()
    report["seed"] = 42  # the median seed is NOT the exploratory selection
    with pytest.raises(RuntimeError, match="exploratory selected seed"):
        validate_v182b_bare_training_report(report, adapter_sha256="adapter", aggregate=aggregate, exploratory=True)
    other = _bare_report()
    other["adapter_checkpoint_sha256"] = "other"  # seed 777 but a different checkpoint than the exploratory selection
    with pytest.raises(RuntimeError, match="exploratory selected seed"):
        validate_v182b_bare_training_report(other, adapter_sha256="other", aggregate=aggregate, exploratory=True)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.update(shared_task_adapter_sha256="ff"), "null shared task adapter"),
        (lambda r: r.update(reference_frame="v132"), "bare MTU3D reference frame"),
        (lambda r: r.update(confirmation_scenes=["s1", "x"]), "confirmation scenes"),
        (lambda r: r.update(formal_hm3d_validation_touched=True), "leakage flag"),
        (lambda r: r.update(synthetic_fixture=True), "synthetic"),
        (lambda r: r["v182_dynamic_layer34_source_audit"].update(ptv3_zero_public_ground_exact_cached_baseline=False), "dynamic layer3->4 audit"),
    ],
)
def test_training_report_integrity_never_waived_in_exploratory_mode(mutate, message):
    report = _bare_report()
    mutate(report)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_training_report(report, adapter_sha256="adapter", aggregate=_exploratory_aggregate(), exploratory=True)


# --------------------------------------------------------------------------- mechanism report


def test_exploratory_mechanism_report_refused_without_flag_admitted_with_it():
    mechanism = _exploratory_mechanism()
    with pytest.raises(RuntimeError, match="exploratory"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding())
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), exploratory=True)
    assert accepted["exploratory_best_seed"] is True and accepted["confirmatory"] is False
    assert accepted["gates_waived_for_exploratory"] == list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES)
    assert accepted["efficacy_gates_failed_informational"] == ["deployed_rule_scene_bootstrap_ci95_low_strictly_positive"]
    assert accepted["preregistered_gate_results"]["deployed_rule_scene_bootstrap_ci95_low_strictly_positive"] is False
    assert accepted["preregistered_gate_results"]["maximum_decision_prediction_change_rate_from_decision_4"] is True
    assert accepted["preregistered_gates"] == V182B_MECHANISM_GATES
    assert accepted["gates_waived_for_pipeline_smoke"] == [] and accepted["pipeline_smoke_only"] is False
    assert accepted["mechanism_replay_ci95_low"] == -7.0 and accepted["mechanism_replay_rescue"] == 52
    assert accepted["not_confirmatory_banner"] == V182B_NOT_CONFIRMATORY_BANNER


def test_confirmatory_mechanism_report_refused_under_exploratory_flag_and_binding_must_be_exploratory():
    with pytest.raises(RuntimeError, match="exploratory=true"):
        validate_v182b_bare_mechanism_report(_bare_mechanism(), binding=_exploratory_binding(), exploratory=True)
    with pytest.raises(RuntimeError, match="exploratory v182b acceptance"):
        validate_v182b_bare_mechanism_report(_exploratory_mechanism(), binding=_binding(), exploratory=True)
    # The binding produced by the training-report validator in exploratory mode is accepted as-is.
    acceptance = validate_v182b_bare_training_report(
        _bare_report(), adapter_sha256="adapter", aggregate=_exploratory_aggregate(), exploratory=True
    )
    validate_v182b_bare_mechanism_report(_exploratory_mechanism(), binding=acceptance, exploratory=True)


def test_exploratory_mechanism_may_fail_all_three_efficacy_gates_only():
    mechanism = _exploratory_mechanism()
    mechanism["predeclared_rule_replays"][V183_DEPLOYED_RULE].update(
        rescue=10, harm=20, net_rescue=-10, gain_over_baseline=-0.01,
        scene_cluster_bootstrap={"ci95_low": -30.0, "scene_count": 11},
    )
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), exploratory=True)
    assert sorted(accepted["efficacy_gates_failed_informational"]) == sorted(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES)


@pytest.mark.parametrize(
    "mutate, message",
    [
        # integrity gates kept: floors, t>=4 Decision-change limit, PTv3-zero exact
        (lambda m: m.update(record_count=299, rows=[{}] * 299), "preregistered gates: \\['minimum_record_count'\\]"),
        (lambda m: (m.update(scene_count=9, scenes=[f"c{i}" for i in range(1, 10)]),
                    m["predeclared_rule_replays"][V183_DEPLOYED_RULE]["scene_cluster_bootstrap"].update(scene_count=9)), "preregistered gates: \\['minimum_scene_count'\\]"),
        (lambda m: m.update(decision_prediction_change_rate_from_decision_4=0.4539), "maximum_decision_prediction_change_rate_from_decision_4"),
        (lambda m: m.update(decision_prediction_change_rate_from_decision_4=0.0201), "maximum_decision_prediction_change_rate_from_decision_4"),
        (lambda m: m["integrity"].update(ptv3_zero_exact_baseline_every_record=False), "integrity"),
        (lambda m: m["mechanism_acceptance"].update(ptv3_zero_exact_baseline_every_record=False), "PTv3-zero"),
        (lambda m: m["integrity"].update(deployed_rule_replay_matches_runtime_every_record=False), "integrity"),
        (lambda m: m["predeclared_rule_replays"][V183_DEPLOYED_RULE]["scene_cluster_bootstrap"].update(scene_count=3), "bootstrap scene_count"),
        # binding / evidence / scope / fixtures
        (lambda m: m.update(selected_gate_adapter_sha256="seed-42-adapter"), "different gate adapter"),
        (lambda m: m.update(selected_source_adapter_sha256="other"), "different Phase-A source"),
        (lambda m: m.update(scenes=["s1"], scene_count=1), "not a subset of the confirmation scenes"),
        (lambda m: m["evidence"].update(teacher_label_sha256="other"), "evidence provenance"),
        (lambda m: m["evidence"].update(gate_adapter_sha256="other"), "evidence provenance"),
        (lambda m: m["evidence"].update(pipeline_smoke_only=True), "pipeline smoke"),
        (lambda m: m["evidence"].update(rollout_policy="frozen_v175_bounded_source_policy"), "v132 provenance markers"),
        (lambda m: m.update(synthetic_fixture=True), "synthetic"),
        (lambda m: m.update(pipeline_smoke_only=True), "synthetic"),
        (lambda m: m.update(rule_selected_from_this_report=True), "scope drifted"),
        (lambda m: m.update(preregistered_gates={}), "echo the preregistered gates"),
        # exploratory marking itself
        (lambda m: m.update(confirmatory=True), "exploratory=true"),
        (lambda m: m.update(exploratory_waived_gates=[]), "exploratory=true"),
        (lambda m: m.update(exploratory_waived_gates=list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES) + ["maximum_decision_prediction_change_rate_from_decision_4"]), "exploratory=true"),
        (lambda m: m.update(not_confirmatory_banner="ok"), "exploratory=true"),
    ],
)
def test_exploratory_mechanism_fails_closed_on_everything_but_efficacy(mutate, message):
    mechanism = _exploratory_mechanism()
    mutate(mechanism)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), exploratory=True)


def test_exploratory_and_smoke_flags_compose_and_smoke_alone_still_refuses_exploratory_marking():
    mechanism = _exploratory_mechanism()
    mechanism["pipeline_smoke_only"] = True
    mechanism["record_count"] = 13
    mechanism["rows"] = [{}] * 13
    with pytest.raises(RuntimeError, match="exploratory"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), pipeline_smoke_only=True)
    accepted = validate_v182b_bare_mechanism_report(
        mechanism, binding=_exploratory_binding(), pipeline_smoke_only=True, exploratory=True
    )
    assert accepted["pipeline_smoke_only"] is True and accepted["exploratory_best_seed"] is True
    aggregate = _exploratory_aggregate()
    aggregate["pipeline_smoke_only"] = True
    with pytest.raises(RuntimeError, match="synthetic"):
        check_v182b_aggregate(aggregate, exploratory=True)
    assert check_v182b_aggregate(aggregate, exploratory=True, pipeline_smoke_only=True)["selected_seed"] == 777


def test_round2_fixtures_untouched():
    # Guard against accidental edits of the shared fixtures used by both test modules.
    assert _bare_aggregate()["passed"] is True and "exploratory" not in _bare_aggregate()
    assert "exploratory" not in _bare_mechanism() and _binding()["teacher_label_sha256"] == LABEL_SHA
    assert deepcopy(_bare_report())["seed"] == 777
