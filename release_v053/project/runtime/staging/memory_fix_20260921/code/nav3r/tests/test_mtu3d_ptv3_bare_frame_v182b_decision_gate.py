"""Decision-change gate mode (E3_DECISIONS r5, 2026-09-19) of the bare-frame v182b validators.

Contract under test:
* ``hard`` (default; a report/aggregate without the key): byte-for-byte the round-2/round-3 behaviour
  on the shared fixtures, the 2 % limit enforced, no new acceptance keys;
* ``descriptive`` is refused without ``exploratory=True`` (aggregate and mechanism report alike) and
  refused when the r5 reason is not quoted verbatim, when the descriptive block is inconsistent, when
  the evidence is not E4, or when the aggregate and the report disagree on the mode;
* ``descriptive`` + ``exploratory=True``: the t>=4 point-branch Decision-change rate (45.39 % for the real
  seed 777) is recorded, and the HARD gate ``deployed_decision_exact_baseline_every_record`` is enforced
  (integrity flag, rate == 1.0, count == record_count, every row's
  ``deployed_decision_logits_exact_baseline`` true);
* both acceptance dicts carry ``decision_change_gate_mode`` and the reason (artifact marking).
"""
from __future__ import annotations

import pytest

from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (
    V182B_DECISION_CHANGE_DESCRIPTIVE_REASON,
    V182B_DECISION_CHANGE_GATE_NAME,
    V182B_DECISION_CHANGE_HARD_REASON,
    V182B_DECISION_CHANGE_POLICY_SOURCE,
    V182B_DEPLOYED_DECISION_EXACT_GATE,
    V182B_MECHANISM_EXPLORATORY_WAIVED_GATES,
    V182B_MECHANISM_GATES,
    V183_DEPLOYED_RULE,
    check_v182b_aggregate,
    decision_change_gate_mode,
    validate_v182b_bare_mechanism_report,
    validate_v182b_bare_training_report,
)
try:  # pytest prepends nav3r/tests (no __init__.py) to sys.path
    from test_mtu3d_ptv3_bare_frame_v182b import _bare_aggregate, _bare_mechanism, _bare_report, _binding
    from test_mtu3d_ptv3_bare_frame_v182b_exploratory import (
        _exploratory_aggregate,
        _exploratory_binding,
        _exploratory_mechanism,
    )
except ImportError:  # pragma: no cover - namespace-package import
    from nav3r.tests.test_mtu3d_ptv3_bare_frame_v182b import _bare_aggregate, _bare_mechanism, _bare_report, _binding  # type: ignore
    from nav3r.tests.test_mtu3d_ptv3_bare_frame_v182b_exploratory import (  # type: ignore
        _exploratory_aggregate,
        _exploratory_binding,
        _exploratory_mechanism,
    )

REAL_CHANGE_RATE = 320 / 705  # E4b R0S2 seed 777, t>=4 rows


def _descriptive_mechanism(*, record_count=1097, change_rate=REAL_CHANGE_RATE, exact_rate=1.0, rows=True):
    """Exploratory mechanism report as build_v182b_deployment_provenance.py --decision-change-gate descriptive writes it."""
    mechanism = _exploratory_mechanism()
    mechanism["record_count"] = record_count
    count = int(round(exact_rate * record_count))
    if rows:
        mechanism["rows"] = [{"deployed_decision_logits_exact_baseline": i < count} for i in range(record_count)]
    mechanism["integrity"][V182B_DEPLOYED_DECISION_EXACT_GATE] = count == record_count
    mechanism["integrity"]["deployed_decision_exact_baseline_count"] = count
    mechanism["decision_prediction_change_rate_from_decision_4"] = change_rate
    mechanism.update(
        decision_change_gate_mode="descriptive",
        decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON,
        decision_change_gate={
            "mode": "descriptive",
            "statistic": "decision_prediction_change_rate_from_decision_4",
            "value": change_rate,
            "preregistered_threshold": 0.02,
            "would_have_passed_threshold": change_rate <= 0.02,
            "enforced": False,
            "hard_gate_enforced_instead": V182B_DEPLOYED_DECISION_EXACT_GATE,
            "deployed_decision_exact_baseline_rate": count / record_count,
            "deployed_decision_exact_baseline_count": count,
        },
    )
    return mechanism


def _descriptive_aggregate():
    aggregate = _exploratory_aggregate()
    aggregate.update(
        decision_change_gate_mode="descriptive",
        decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON,
    )
    return aggregate


def _descriptive_binding():
    binding = _exploratory_binding()
    binding.update(decision_change_gate_mode="descriptive", decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON)
    return binding


# --------------------------------------------------------------------------- hard mode unchanged


def test_hard_mode_default_is_unchanged_on_the_shared_fixtures():
    assert decision_change_gate_mode(_bare_mechanism()) == "hard" and decision_change_gate_mode(_bare_aggregate()) == "hard"
    accepted = validate_v182b_bare_mechanism_report(_bare_mechanism(), binding=_binding())
    assert "decision_change_gate_mode" not in accepted and "decision_change_gate" not in accepted
    assert V182B_DEPLOYED_DECISION_EXACT_GATE not in accepted["preregistered_gate_results"]
    assert accepted["preregistered_gate_results"][V182B_DECISION_CHANGE_GATE_NAME] is True
    training = validate_v182b_bare_training_report(_bare_report(), adapter_sha256="adapter", aggregate=_bare_aggregate())
    assert "decision_change_gate_mode" not in training
    # the 2 % limit is still enforced in hard mode, confirmatory and exploratory alike
    hard = _bare_mechanism()
    hard["decision_prediction_change_rate_from_decision_4"] = REAL_CHANGE_RATE
    with pytest.raises(RuntimeError, match=V182B_DECISION_CHANGE_GATE_NAME):
        validate_v182b_bare_mechanism_report(hard, binding=_binding())
    exploratory_hard = _exploratory_mechanism()
    exploratory_hard["decision_prediction_change_rate_from_decision_4"] = REAL_CHANGE_RATE
    with pytest.raises(RuntimeError, match=V182B_DECISION_CHANGE_GATE_NAME):
        validate_v182b_bare_mechanism_report(exploratory_hard, binding=_exploratory_binding(), exploratory=True)


def test_explicit_hard_mode_is_echoed_and_still_enforced():
    mechanism = _exploratory_mechanism()
    mechanism.update(decision_change_gate_mode="hard", decision_change_gate_reason=V182B_DECISION_CHANGE_HARD_REASON)
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), exploratory=True)
    assert accepted["decision_change_gate_mode"] == "hard" and accepted["decision_change_gate_reason"] == V182B_DECISION_CHANGE_HARD_REASON
    assert "gates_descriptive_not_enforced" not in accepted
    mechanism["decision_prediction_change_rate_from_decision_4"] = 0.0201
    with pytest.raises(RuntimeError, match=V182B_DECISION_CHANGE_GATE_NAME):
        validate_v182b_bare_mechanism_report(mechanism, binding=_exploratory_binding(), exploratory=True)
    # explicit hard mode is also fine in the confirmatory path (no exploratory marking needed)
    confirmatory = _bare_mechanism()
    confirmatory.update(decision_change_gate_mode="hard", decision_change_gate_reason=V182B_DECISION_CHANGE_HARD_REASON)
    assert validate_v182b_bare_mechanism_report(confirmatory, binding=_binding())["decision_change_gate_mode"] == "hard"


def test_unknown_mode_is_refused():
    mechanism = _bare_mechanism()
    mechanism["decision_change_gate_mode"] = "waived"
    with pytest.raises(RuntimeError, match="unknown decision_change_gate_mode"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding())
    aggregate = _bare_aggregate()
    aggregate["decision_change_gate_mode"] = "soft"
    with pytest.raises(RuntimeError, match="unknown decision_change_gate_mode"):
        check_v182b_aggregate(aggregate)


# --------------------------------------------------------------------------- descriptive refused without exploratory


def test_descriptive_mechanism_report_is_refused_in_the_confirmatory_path():
    mechanism = _descriptive_mechanism()
    # exploratory marking is checked first (the report is exploratory); a purely confirmatory-looking
    # report with the descriptive mode is refused on the mode itself.
    with pytest.raises(RuntimeError, match="exploratory"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding())
    confirmatory_looking = _bare_mechanism()
    confirmatory_looking.update(decision_change_gate_mode="descriptive", decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON)
    with pytest.raises(RuntimeError, match="descriptive Decision-change gate mode.*refused without --allow-v182b-exploratory-provenance"):
        validate_v182b_bare_mechanism_report(confirmatory_looking, binding=_binding())
    # and even with exploratory=True a non-exploratory report in descriptive mode is refused (marking)
    with pytest.raises(RuntimeError, match="exploratory=true"):
        validate_v182b_bare_mechanism_report(confirmatory_looking, binding=_exploratory_binding(), exploratory=True)


def test_descriptive_aggregate_is_refused_in_the_confirmatory_path_and_echoed_under_exploratory():
    aggregate = _descriptive_aggregate()
    with pytest.raises(RuntimeError, match="exploratory"):
        check_v182b_aggregate(aggregate)
    plain = _bare_aggregate()
    plain.update(decision_change_gate_mode="descriptive", decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON)
    with pytest.raises(RuntimeError, match="descriptive Decision-change gate mode"):
        check_v182b_aggregate(plain)
    assert check_v182b_aggregate(aggregate, exploratory=True)["selected_seed"] == 777
    accepted = validate_v182b_bare_training_report(_bare_report(), adapter_sha256="adapter", aggregate=aggregate, exploratory=True)
    assert accepted["decision_change_gate_mode"] == "descriptive"
    assert accepted["decision_change_gate_reason"] == V182B_DECISION_CHANGE_DESCRIPTIVE_REASON
    assert accepted["exploratory_best_seed"] is True and accepted["confirmatory"] is False
    # that acceptance is a valid binding for a descriptive-mode mechanism report
    validate_v182b_bare_mechanism_report(_descriptive_mechanism(), binding=accepted, exploratory=True)


def test_descriptive_aggregate_requires_the_r5_reason():
    aggregate = _descriptive_aggregate()
    aggregate["decision_change_gate_reason"] = "lead said so"
    with pytest.raises(RuntimeError, match="r5 reason verbatim"):
        check_v182b_aggregate(aggregate, exploratory=True)
    aggregate.pop("decision_change_gate_reason")
    with pytest.raises(RuntimeError, match="r5 reason verbatim"):
        check_v182b_aggregate(aggregate, exploratory=True)


# --------------------------------------------------------------------------- descriptive accepted with exploratory


def test_descriptive_mechanism_report_accepted_with_exploratory_and_hard_gate_enforced():
    mechanism = _descriptive_mechanism()
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), exploratory=True)
    assert accepted["exploratory_best_seed"] is True and accepted["confirmatory"] is False
    assert accepted["decision_change_gate_mode"] == "descriptive"
    assert accepted["decision_change_gate_reason"] == V182B_DECISION_CHANGE_DESCRIPTIVE_REASON
    assert accepted["gates_descriptive_not_enforced"] == [V182B_DECISION_CHANGE_GATE_NAME]
    assert accepted["hard_gate_enforced_instead"] == V182B_DEPLOYED_DECISION_EXACT_GATE
    assert accepted["deployed_decision_exact_baseline_every_record"] is True
    results = accepted["preregistered_gate_results"]
    assert results[V182B_DEPLOYED_DECISION_EXACT_GATE] is True
    assert results[V182B_DECISION_CHANGE_GATE_NAME] is False  # recorded, not enforced
    block = accepted["decision_change_gate"]
    assert block["mode"] == "descriptive" and block["enforced"] is False
    assert block["value"] == pytest.approx(REAL_CHANGE_RATE) and block["preregistered_threshold"] == 0.02
    assert block["would_have_passed_threshold"] is False
    assert block["deployed_decision_exact_baseline_rate"] == 1.0 and block["deployed_decision_exact_baseline_count"] == 1097
    assert accepted["decision_change_gate_policy_source"] == V182B_DECISION_CHANGE_POLICY_SOURCE
    assert accepted["preregistered_gates"] == V182B_MECHANISM_GATES  # threshold it would have been compared to
    assert accepted["gates_waived_for_exploratory"] == list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES)
    assert accepted["decision_prediction_change_rate_from_decision_4"] == pytest.approx(REAL_CHANGE_RATE)
    # binding without a declared mode (older acceptance) is still accepted; a hard-mode binding is not
    validate_v182b_bare_mechanism_report(_descriptive_mechanism(), binding=_exploratory_binding(), exploratory=True)
    hard_binding = _exploratory_binding()
    hard_binding["decision_change_gate_mode"] = "hard"
    with pytest.raises(RuntimeError, match="differs from the aggregate"):
        validate_v182b_bare_mechanism_report(_descriptive_mechanism(), binding=hard_binding, exploratory=True)


def test_descriptive_mode_still_records_a_passing_change_rate():
    mechanism = _descriptive_mechanism(change_rate=0.001)
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), exploratory=True)
    assert accepted["decision_change_gate"]["would_have_passed_threshold"] is True
    assert accepted["preregistered_gate_results"][V182B_DECISION_CHANGE_GATE_NAME] is True


@pytest.mark.parametrize(
    "mutate, message",
    [
        # the HARD gate: deployed Decision exact baseline on EVERY record
        (lambda m: m["rows"].__setitem__(5, {"deployed_decision_logits_exact_baseline": False}), V182B_DEPLOYED_DECISION_EXACT_GATE),
        (lambda m: m["rows"].__setitem__(0, {}), V182B_DEPLOYED_DECISION_EXACT_GATE),
        (lambda m: m["integrity"].update({V182B_DEPLOYED_DECISION_EXACT_GATE: False}), V182B_DEPLOYED_DECISION_EXACT_GATE),
        (lambda m: m["integrity"].pop(V182B_DEPLOYED_DECISION_EXACT_GATE), V182B_DEPLOYED_DECISION_EXACT_GATE),
        (lambda m: m["decision_change_gate"].update(deployed_decision_exact_baseline_rate=0.999), V182B_DEPLOYED_DECISION_EXACT_GATE),
        (lambda m: m["decision_change_gate"].update(deployed_decision_exact_baseline_count=1096), V182B_DEPLOYED_DECISION_EXACT_GATE),
        # marking / reason / block consistency
        (lambda m: m.update(decision_change_gate_reason="lead said so"), "r5 reason verbatim"),
        (lambda m: m.pop("decision_change_gate_reason"), "r5 reason verbatim"),
        (lambda m: m.update(decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON.replace("45.4%", "45%")), "r5 reason verbatim"),
        (lambda m: m.pop("decision_change_gate"), "decision_change_gate block"),
        (lambda m: m["decision_change_gate"].update(enforced=True), "decision_change_gate block"),
        (lambda m: m["decision_change_gate"].update(value=0.01), "decision_change_gate block"),
        (lambda m: m["decision_change_gate"].update(preregistered_threshold=0.5), "decision_change_gate block"),
        (lambda m: m["decision_change_gate"].update(hard_gate_enforced_instead="none"), "decision_change_gate block"),
        (lambda m: m["decision_change_gate"].update(mode="hard"), "decision_change_gate block"),
        # only E4 evidence carries the per-row deployed Decision check
        (lambda m: m["evidence"].update(source="frozen_gate_probe"), "requires E4 evidence"),
        # nothing else is relaxed by the descriptive mode
        (lambda m: m.update(record_count=299, rows=[{"deployed_decision_logits_exact_baseline": True}] * 299), "minimum_record_count"),
        (lambda m: m["integrity"].update(ptv3_zero_exact_baseline_every_record=False), "integrity"),
        (lambda m: m.update(selected_gate_adapter_sha256="seed-42-adapter"), "different gate adapter"),
        (lambda m: m.update(synthetic_fixture=True), "synthetic"),
        (lambda m: m.update(exploratory_waived_gates=list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES) + [V182B_DECISION_CHANGE_GATE_NAME]), "exploratory=true"),
    ],
)
def test_descriptive_mode_fails_closed(mutate, message):
    mechanism = _descriptive_mechanism()
    mutate(mechanism)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), exploratory=True)


def test_descriptive_mode_without_rows_relies_on_integrity_and_counts():
    mechanism = _descriptive_mechanism(rows=False)
    mechanism.pop("rows", None)
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), exploratory=True)
    assert accepted["preregistered_gate_results"][V182B_DEPLOYED_DECISION_EXACT_GATE] is True
    mechanism["integrity"]["deployed_decision_exact_baseline_count"] = 1096
    mechanism["decision_change_gate"]["deployed_decision_exact_baseline_count"] = 1096
    with pytest.raises(RuntimeError, match=V182B_DEPLOYED_DECISION_EXACT_GATE):
        validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), exploratory=True)


def test_descriptive_mode_composes_with_pipeline_smoke_but_never_waives_the_hard_gate():
    mechanism = _descriptive_mechanism(record_count=13)
    mechanism["pipeline_smoke_only"] = True
    accepted = validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), pipeline_smoke_only=True, exploratory=True)
    assert accepted["pipeline_smoke_only"] is True and accepted["decision_change_gate_mode"] == "descriptive"
    mechanism["rows"][3] = {"deployed_decision_logits_exact_baseline": False}
    with pytest.raises(RuntimeError, match=V182B_DEPLOYED_DECISION_EXACT_GATE):
        validate_v182b_bare_mechanism_report(mechanism, binding=_descriptive_binding(), pipeline_smoke_only=True, exploratory=True)


def test_shared_fixtures_untouched():
    assert "decision_change_gate_mode" not in _bare_mechanism() and "decision_change_gate_mode" not in _exploratory_mechanism()
    assert "decision_change_gate_mode" not in _bare_aggregate() and "decision_change_gate_mode" not in _exploratory_aggregate()
