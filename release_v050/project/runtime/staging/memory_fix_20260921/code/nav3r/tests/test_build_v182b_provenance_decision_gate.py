"""Builder side of the Decision-change gate mode (scripts/build_v182b_deployment_provenance.py).

* ``rows_from_e4_records`` records the E4 per-row ``checks.deployed_decision_logits_exact_baseline`` and
  the every-record integrity flag / count;
* ``build_bare_mechanism_report(decision_change_gate_mode=...)``: hard mode unchanged (the 2 % limit is a
  gate, no deployed-Decision gate key); descriptive mode records the statistic, enforces the deployed
  Decision gate instead, refuses probe evidence, and marks the report with the mode and the r5 reason;
* ``check_decision_change_gate_args``: descriptive refused without --exploratory-seed / --e4-evaluation;
* a descriptive-mode report built here, marked exploratory as ``main()`` does, is admitted by the worker
  validator only under ``exploratory=True`` and with the hard gate enforced.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import random

import pytest

from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (
    V182B_DECISION_CHANGE_DESCRIPTIVE_REASON,
    V182B_DECISION_CHANGE_GATE_NAME,
    V182B_DECISION_CHANGE_HARD_REASON,
    V182B_DEPLOYED_DECISION_EXACT_GATE,
    V182B_MECHANISM_EXPLORATORY_WAIVED_GATES,
    V182B_NOT_CONFIRMATORY_BANNER,
    V183_DEPLOYED_RULE,
    validate_v182b_bare_mechanism_report,
)
try:  # pytest prepends nav3r/tests (no __init__.py) to sys.path
    from test_mtu3d_ptv3_bare_frame_v182b import _evidence
    from test_mtu3d_ptv3_bare_frame_v182b_exploratory import _exploratory_binding
except ImportError:  # pragma: no cover
    from nav3r.tests.test_mtu3d_ptv3_bare_frame_v182b import _evidence  # type: ignore
    from nav3r.tests.test_mtu3d_ptv3_bare_frame_v182b_exploratory import _exploratory_binding  # type: ignore

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_v182b_deployment_provenance.py"
_spec = importlib.util.spec_from_file_location("build_v182b_deployment_provenance", _SCRIPT)
builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(builder)  # type: ignore[union-attr]

SCENES = [f"c{i}" for i in range(1, 13)]  # 12 confirmation scenes (>= 10)


def _e4_evidence(source="e4_offline_gate_evaluation"):
    return dict(_evidence(source), records_path="/tmp/synthetic.records.jsonl")


def _e4_record(episode, index, scene, *, point_changes_decision, deployed_exact=True, object_active=True, base_correct=0, point_correct=1):
    """One E4 record consistent with the runtime rule (first 4 decisions baseline; Decision change rejects)."""
    accept = index > 3 and not point_changes_decision  # frontier margin 0.3 >= 0.025 is always safe here
    baseline = dict(candidate_prediction=10, action_correct=base_correct, online_decision_prediction=1 if object_active else 0)
    public = dict(candidate_prediction=11, action_correct=point_correct, decision_logits_exact_baseline=False,
                  online_decision_prediction=(0 if object_active else 1) if point_changes_decision else baseline["online_decision_prediction"])
    chosen = public if accept else baseline
    # ``deployed_exact`` drives the evaluator's per-row check (what the new hard gate reads); the deployed
    # branch's own flag stays true so the pre-existing integrity check does not mask the new gate.
    deployed = dict(candidate_prediction=chosen["candidate_prediction"], action_correct=chosen["action_correct"], decision_logits_exact_baseline=True)
    return dict(
        identity=f"{episode}:{index}", scene=scene, decision_index=index,
        branches=dict(baseline=baseline, point_public=public, point_deployed_v183=deployed),
        v183=dict(accept_point_branch=accept, online_choose_object=object_active, point_decision_prediction_changed=point_changes_decision,
                  active_top2_margin=0.3, early_forced_frontier=index <= 3, frontier_margin_safe=True, frontier_margin_threshold=0.025),
        checks=dict(ptv3_zero_exact_baseline=True, deployed_decision_logits_exact_baseline=deployed_exact),
    )


def _write_records(tmp_path, records, name="records.jsonl"):
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def _synthetic_e4(tmp_path, *, n_episodes=30, decisions=12, change_rate=0.45, bad_deployed=()):
    rng = random.Random(20260919)
    records = []
    for e in range(n_episodes):
        scene = SCENES[e % len(SCENES)]
        for t in range(decisions):
            changes = rng.random() < change_rate
            records.append(_e4_record(f"ep{e:03d}", t, scene, point_changes_decision=changes, object_active=rng.random() < 0.55,
                                      base_correct=int(rng.random() < 0.12), point_correct=int(rng.random() < 0.15),
                                      deployed_exact=(f"ep{e:03d}", t) not in set(bad_deployed)))
    return _write_records(tmp_path, records), records


def test_rows_from_e4_records_carry_the_deployed_decision_check(tmp_path):
    path, records = _synthetic_e4(tmp_path, n_episodes=4, decisions=6, bad_deployed=[("ep001", 5)])
    rows, integrity = builder.rows_from_e4_records(path, allowed_scenes=set(SCENES))
    assert len(rows) == len(records)
    assert integrity[V182B_DEPLOYED_DECISION_EXACT_GATE] is False
    assert integrity["deployed_decision_exact_baseline_count"] == len(records) - 1
    bad = [r for r in rows if r["identity"] == "ep001:5"]
    assert bad and bad[0]["deployed_decision_logits_exact_baseline"] is False
    assert all(r["deployed_decision_logits_exact_baseline"] is True for r in rows if r["identity"] != "ep001:5")
    good_path, _ = _synthetic_e4(tmp_path, n_episodes=4, decisions=6)
    _, good = builder.rows_from_e4_records(good_path, allowed_scenes=set(SCENES))
    assert good[V182B_DEPLOYED_DECISION_EXACT_GATE] is True and good["deployed_decision_exact_baseline_count"] == 24
    assert good["deployed_rule_replay_matches_runtime_every_record"] is True


def test_hard_mode_report_unchanged_and_descriptive_mode_marks_and_swaps_the_gate(tmp_path):
    path, _ = _synthetic_e4(tmp_path)
    rows, integrity = builder.rows_from_e4_records(path, allowed_scenes=set(SCENES))
    hard = builder.build_bare_mechanism_report(rows, integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                               selected_source_sha256="source", bootstrap_resamples=200)
    assert hard["decision_change_gate_mode"] == "hard" and hard["decision_change_gate_reason"] == V182B_DECISION_CHANGE_HARD_REASON
    assert hard["decision_change_gate"]["enforced"] is True and hard["decision_change_gate"]["hard_gate_enforced_instead"] is None
    assert V182B_DEPLOYED_DECISION_EXACT_GATE not in hard["preregistered_gate_results"]
    assert hard["preregistered_gate_results"]["decision_prediction_change_rate_from_decision_4_within_limit"] is False
    assert hard["mechanism_acceptance"]["deployed_rule_gates_passed"] is False  # the 2 % limit still gates in hard mode
    assert hard["decision_prediction_change_rate_from_decision_4"] > 0.3
    descriptive = builder.build_bare_mechanism_report(rows, integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                                      selected_source_sha256="source", bootstrap_resamples=200,
                                                      decision_change_gate_mode="descriptive")
    assert descriptive["decision_change_gate_mode"] == "descriptive"
    assert descriptive["decision_change_gate_reason"] == V182B_DECISION_CHANGE_DESCRIPTIVE_REASON
    block = descriptive["decision_change_gate"]
    assert block["mode"] == "descriptive" and block["enforced"] is False and block["preregistered_threshold"] == 0.02
    assert block["value"] == hard["decision_change_gate"]["value"] and block["would_have_passed_threshold"] is False
    assert block["hard_gate_enforced_instead"] == V182B_DEPLOYED_DECISION_EXACT_GATE
    assert block["deployed_decision_exact_baseline_rate"] == 1.0 and block["deployed_decision_exact_baseline_count"] == len(rows)
    assert block["by_candidate_class_from_decision_4"]["object"]["rows"] + block["by_candidate_class_from_decision_4"]["frontier"]["rows"] == block["rows_from_decision_4"]
    assert descriptive["preregistered_gate_results"][V182B_DEPLOYED_DECISION_EXACT_GATE] is True
    assert descriptive["preregistered_gate_results"]["decision_prediction_change_rate_from_decision_4_within_limit"] is False
    # every other gate result is identical between the two modes
    for name, ok in hard["preregistered_gate_results"].items():
        assert descriptive["preregistered_gate_results"][name] is ok
    # the descriptive statistic never decides; the deployed-Decision gate does
    other = [ok for name, ok in descriptive["preregistered_gate_results"].items()
             if name not in ("decision_prediction_change_rate_from_decision_4_within_limit",)]
    assert descriptive["mechanism_acceptance"]["deployed_rule_gates_passed"] is all(other)
    assert descriptive["mechanism_acceptance"]["deployed_rule_gates_passed_including_descriptive_statistic"] is False
    assert descriptive["preregistered_gates"] == hard["preregistered_gates"]  # the threshold it would have been compared to
    assert all(r["deployed_decision_logits_exact_baseline"] is True for r in descriptive["rows"])


def test_descriptive_mode_hard_gate_fails_on_one_bad_record(tmp_path):
    path, _ = _synthetic_e4(tmp_path, bad_deployed=[("ep007", 9)])
    rows, integrity = builder.rows_from_e4_records(path, allowed_scenes=set(SCENES))
    report = builder.build_bare_mechanism_report(rows, integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                                 selected_source_sha256="source", bootstrap_resamples=200, decision_change_gate_mode="descriptive")
    assert report["preregistered_gate_results"][V182B_DEPLOYED_DECISION_EXACT_GATE] is False
    assert report["mechanism_acceptance"]["deployed_rule_gates_passed"] is False
    assert report["decision_change_gate"]["deployed_decision_exact_baseline_count"] == len(rows) - 1


def test_descriptive_mode_refuses_probe_evidence():
    integrity = {"ptv3_zero_exact_baseline_every_record": True, V182B_DEPLOYED_DECISION_EXACT_GATE: None, "deployed_decision_exact_baseline_count": None}
    with pytest.raises(ValueError, match="requires E4 evidence"):
        builder.build_bare_mechanism_report([], integrity, evidence=_e4_evidence("frozen_gate_probe"), selected_adapter_sha256="a",
                                            selected_source_sha256="s", decision_change_gate_mode="descriptive")
    with pytest.raises(ValueError, match="decision_change_gate_mode"):
        builder.build_bare_mechanism_report([], integrity, evidence=_e4_evidence(), selected_adapter_sha256="a", selected_source_sha256="s",
                                            decision_change_gate_mode="waived")


def test_cli_guard_descriptive_only_with_exploratory_seed_and_e4():
    def ns(**kw):
        base = dict(decision_change_gate="hard", exploratory_seed=None, e4_evaluation=None)
        base.update(kw)
        return argparse.Namespace(**base)

    assert builder.check_decision_change_gate_args(ns()) == "hard"
    assert builder.check_decision_change_gate_args(ns(exploratory_seed=777, e4_evaluation=Path("e4.json"))) == "hard"
    with pytest.raises(SystemExit, match="ONLY together with --exploratory-seed"):
        builder.check_decision_change_gate_args(ns(decision_change_gate="descriptive", e4_evaluation=Path("e4.json")))
    with pytest.raises(SystemExit, match="requires --e4-evaluation"):
        builder.check_decision_change_gate_args(ns(decision_change_gate="descriptive", exploratory_seed=777))
    assert builder.check_decision_change_gate_args(ns(decision_change_gate="descriptive", exploratory_seed=777, e4_evaluation=Path("e4.json"))) == "descriptive"
    with pytest.raises(SystemExit, match="must be one of"):
        builder.check_decision_change_gate_args(ns(decision_change_gate="soft"))
    # argparse default and choices
    parser_defaults = builder.parse_args.__code__.co_consts
    assert "--decision-change-gate" in parser_defaults


def _mark_exploratory(report, *, descriptive):
    """The exploratory marking main() adds to the mechanism report."""
    report.update(exploratory=True, confirmatory=False, not_confirmatory_banner=V182B_NOT_CONFIRMATORY_BANNER,
                  exploratory_waived_gates=list(V182B_MECHANISM_EXPLORATORY_WAIVED_GATES))
    return report


def test_builder_descriptive_report_admitted_by_the_worker_validator_only_under_exploratory(tmp_path):
    path, _ = _synthetic_e4(tmp_path)
    rows, integrity = builder.rows_from_e4_records(path, allowed_scenes=set(SCENES))
    report = builder.build_bare_mechanism_report(rows, integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                                 selected_source_sha256="source", bootstrap_resamples=200, decision_change_gate_mode="descriptive")
    _mark_exploratory(report, descriptive=True)
    binding = _exploratory_binding()
    binding["confirmation_scenes"] = list(SCENES)
    binding.update(decision_change_gate_mode="descriptive", decision_change_gate_reason=V182B_DECISION_CHANGE_DESCRIPTIVE_REASON)
    with pytest.raises(RuntimeError, match="exploratory"):
        validate_v182b_bare_mechanism_report(report, binding=binding)
    accepted = validate_v182b_bare_mechanism_report(report, binding=binding, exploratory=True)
    assert accepted["decision_change_gate_mode"] == "descriptive"
    assert accepted["gates_descriptive_not_enforced"] == [V182B_DECISION_CHANGE_GATE_NAME]
    assert accepted["preregistered_gate_results"][V182B_DEPLOYED_DECISION_EXACT_GATE] is True
    assert accepted["preregistered_gate_results"][V182B_DECISION_CHANGE_GATE_NAME] is False
    assert accepted["decision_change_gate"]["value"] == report["decision_prediction_change_rate_from_decision_4"]
    # the same rows in HARD mode are refused by the validator in both paths (the 2 % limit)
    hard = _mark_exploratory(builder.build_bare_mechanism_report(rows, integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                                                 selected_source_sha256="source", bootstrap_resamples=200), descriptive=False)
    hard_binding = dict(binding, decision_change_gate_mode="hard", decision_change_gate_reason=V182B_DECISION_CHANGE_HARD_REASON)
    with pytest.raises(RuntimeError, match=V182B_DECISION_CHANGE_GATE_NAME):
        validate_v182b_bare_mechanism_report(hard, binding=hard_binding, exploratory=True)
    # a bad deployed record makes the descriptive-mode report inadmissible too
    bad_path, _ = _synthetic_e4(tmp_path, bad_deployed=[("ep003", 4)])
    bad_rows, bad_integrity = builder.rows_from_e4_records(bad_path, allowed_scenes=set(SCENES))
    bad = _mark_exploratory(builder.build_bare_mechanism_report(bad_rows, bad_integrity, evidence=_e4_evidence(), selected_adapter_sha256="adapter",
                                                                selected_source_sha256="source", bootstrap_resamples=200, decision_change_gate_mode="descriptive"),
                            descriptive=True)
    with pytest.raises(RuntimeError, match=V182B_DEPLOYED_DECISION_EXACT_GATE):
        validate_v182b_bare_mechanism_report(bad, binding=binding, exploratory=True)
