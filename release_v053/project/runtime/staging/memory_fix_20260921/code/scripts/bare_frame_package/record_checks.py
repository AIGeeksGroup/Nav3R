"""Shared record-provenance and audit-coverage checks for the bare_frame E5/E6 packages.

Used by analyze_e5.py (--final) and by every binding E6 look (analyze_e6.py --look k) BEFORE any
gate or boundary decision is taken, so that no un-audited or mis-launched record can feed a
decision.  Pure functions over already-loaded record dicts; raise AssertionError with the offending
identity on the first violation.

Record fields asserted (nav3r run records):
  policy, shared_task_adapter, point_adapter_kind, point_adapter_checkpoint_sha256,
  v182_runtime_acceptance{schema, pipeline_smoke_only, adapter_sha256}, v183_runtime_acceptance,
  candidate_local_control_mode, maximum_episode_steps, initial_scan_steps, decision_count,
  official_goal_coordinates_passed_to_policy / _to_low_level_controller.
Audit rows (schema nav3r-bare-frame-nav-audit/v1, one per decision) must pass every invariant in
run_panel.AUDIT_INVARIANTS, belong to the arm, and cover every decision index of the record.
Exploratory (E5X) packages: every acceptance and audit row must carry exploratory_best_seed=true and
confirmatory=false (spec["exploratory"] / provenance["exploratory"]); confirmatory packages must not.
"""
import collections

V182B_ACCEPTANCE_SCHEMA = "nav3r-v182b-bare-layer34-quality-runtime-acceptance/v1"
V183B_ACCEPTANCE_SCHEMA = "nav3r-v183-active-class-safe-bare-runtime-acceptance/v1"
AUDIT_INVARIANTS = ["task_adapter_absent", "baseline_ground_exact_native", "baseline_decision_exact_native",
                    "final_ground_exact_expected_branch", "frozen_versions_unchanged", "no_gradient_graph"]
EXACT_BARE_INVARIANTS = ["final_ground_exact_native", "final_decision_exact_native"]


def audit_by_identity(rows, arm, spec):
    """Group audit rows by identity after asserting every invariant of the arm."""
    out = collections.defaultdict(list)
    for x in rows:
        assert x["arm"] == arm and x.get("schema") == "nav3r-bare-frame-nav-audit/v1", x
        assert all(x[k] is True for k in AUDIT_INVARIANTS), x
        assert x["arbitration_enabled"] is spec["v183"] and x["point_control"] == spec["point_control"], x
        assert bool(x.get("exploratory_best_seed", False)) is bool(spec.get("exploratory", False)), x
        if spec.get("exploratory"):
            assert x["confirmatory"] is False, x
        if spec["v183"]:
            assert x["final_decision_exact_native"] is True, x
        if spec["expect_exact_bare"]:
            assert all(x[k] is True for k in EXACT_BARE_INVARIANTS), x
        out[x["identity_sha256"]].append(x)
    return out


def check_run_record(x, arm, spec, provenance):
    """Provenance of one record of a run arm (Nav3R point policy, bare adapter, no task adapter)."""
    k = x["identity_sha256"]
    assert x["status"] == "complete", (arm, k)
    assert x["policy"] == "nav3r_zplusm_mtu3d" and x["shared_task_adapter"] is None, (arm, k)
    assert x["point_adapter_kind"] == "candidate_local_v182", (arm, k)
    assert x["point_adapter_checkpoint_sha256"] == provenance["adapter_checkpoint_sha256"], (arm, k)
    acc = x["v182_runtime_acceptance"] or {}
    assert acc.get("schema") == V182B_ACCEPTANCE_SCHEMA and acc.get("pipeline_smoke_only") is False, (arm, k)
    assert acc.get("adapter_sha256") == provenance["adapter_checkpoint_sha256"], (arm, k)
    assert acc.get("shared_task_adapter_sha256") is None and acc.get("reference_frame") == "bare_mtu3d", (arm, k)
    exploratory = bool(provenance.get("exploratory", False))
    assert bool(spec.get("exploratory", False)) is exploratory, (arm, k)
    assert bool(acc.get("exploratory_best_seed", False)) is exploratory, (arm, k)
    if exploratory:
        assert acc.get("confirmatory") is False and acc.get("selected_by") == "exploratory_best_seed", (arm, k)
    v183 = x["v183_runtime_acceptance"]
    assert (v183 is not None) is bool(spec["v183"]), (arm, k)
    if v183 is not None:
        assert v183.get("schema") == V183B_ACCEPTANCE_SCHEMA and v183.get("pipeline_smoke_only") is False, (arm, k)
        assert v183.get("bound_adapter_sha256") == provenance["adapter_checkpoint_sha256"], (arm, k)
        assert bool(v183.get("exploratory_best_seed", False)) is exploratory, (arm, k)
        if exploratory:
            assert v183.get("confirmatory") is False, (arm, k)
    assert x["candidate_local_control_mode"] == spec["point_control"], (arm, k)
    assert x["maximum_episode_steps"] == 500 and x["initial_scan_steps"] == 12, (arm, k)
    assert not x["official_goal_coordinates_passed_to_policy"], (arm, k)
    assert not x["official_goal_coordinates_passed_to_low_level_controller"], (arm, k)


def check_bare_record(x):
    """Provenance of one E1 bare record (frozen MTU3D, nothing else)."""
    k = x["identity_sha256"]
    assert x["status"] == "complete" and x["policy"] == "mtu3d_baseline", k
    assert x["shared_task_adapter"] is None and x["point_adapter_kind"] is None, k
    assert x.get("v182_runtime_acceptance") is None and x.get("v183_runtime_acceptance") is None, k
    assert x["maximum_episode_steps"] == 500 and x["initial_scan_steps"] == 12, k
    assert not x["official_goal_coordinates_passed_to_policy"], k
    assert not x["official_goal_coordinates_passed_to_low_level_controller"], k


def check_arm(arm, spec, rows, keys, audit_rows, provenance):
    """Full check of a run arm on `keys`: record provenance + audit coverage.  Returns a summary."""
    audit = audit_by_identity(audit_rows, arm, spec)
    for k in keys:
        assert k in rows, (arm, "missing", k)
        check_run_record(rows[k], arm, spec, provenance)
        n = rows[k]["decision_count"]
        assert len(audit.get(k, [])) == n and len({a["decision_index"] for a in audit.get(k, [])}) == n, (arm, "audit coverage", k)
    return dict(arm=arm, records=len(keys), audit_rows=sum(len(audit[k]) for k in keys),
                decisions=sum(rows[k]["decision_count"] for k in keys))


def check_bare_arm(rows, keys):
    for k in keys:
        assert k in rows, ("bare", "missing", k)
        check_bare_record(rows[k])
    return dict(arm="bare", records=len(keys))


def decision_disagreement(audit, keys, from_index=4):
    late = [x for k in keys for x in audit.get(k, []) if x["decision_index"] >= from_index and x["fusion_active"]]
    changed = sum(int(bool(x["point_decision_argmax_changed"])) for x in late)
    return dict(decisions=len(late), changed=changed, rate=(changed / len(late)) if late else 0.0)


def exact_bare_audit(audit, keys):
    """Primary exact-bare control gate: every decision of the arm is bitwise native bare."""
    rows = [x for k in keys for x in audit.get(k, [])]
    ok = [x for x in rows if all(x[inv] is True for inv in EXACT_BARE_INVARIANTS)]
    return dict(decisions=len(rows), bitwise_exact=len(ok), all_exact=len(ok) == len(rows) and bool(rows))


def decision_exact_native_audit(audit, keys):
    """Descriptive-mode online Decision gate (E3_DECISIONS r5): the published Decision tensor of every
    audited decision of a v183 arm is bitwise the native bare Decision (audit field final_decision_exact_native)."""
    rows = [x for k in keys for x in audit.get(k, [])]
    exact = sum(1 for x in rows if x["final_decision_exact_native"] is True)
    return dict(decisions=len(rows), exact=exact, rate=(exact / len(rows)) if rows else 0.0, all_exact=bool(rows) and exact == len(rows))
