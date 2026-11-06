"""Oracle-aware record-provenance and audit-coverage checks for the pcv nav-arm package.

scripts/bare_frame_package/record_checks.py:71,82 asserts
`not x["official_goal_coordinates_passed_to_policy"]` and will REFUSE an oracle record by design.
That refusal is correct: an oracle record is a cheating upper bound and must never be pooled with
honest records.  This module is the checker that knows about the oracle arm; it asserts the flag
matches the arm's declared oracle status EXACTLY (true for an oracle arm, false for every other),
so a non-oracle arm that leaked goal coordinates is caught just as hard.

Run `python record_checks.py --package <dir>` for a standalone pass over everything already
produced, or import `check_package` from an analysis script.
"""
import argparse
import collections
import json
from pathlib import Path

AUDIT_SCHEMA = "nav3r-pcv-nav-arm-audit/v1"
AUDIT_INVARIANTS = ["task_adapter_absent", "baseline_exact_native", "decision_exact_native",
                    "frontier_logits_unchanged", "frozen_versions_unchanged", "no_gradient_graph"]


def check_audit_row(x, arm, spec):
    assert x.get("schema") == AUDIT_SCHEMA and x["arm"] == arm, x
    assert all(x[k] is True for k in AUDIT_INVARIANTS), x
    assert x["oracle"] is bool(spec["oracle"]), x
    assert x["cheating_upper_bound"] is bool(spec["oracle"]), x
    assert x["confirmatory"] is False, x
    assert x["rerank"] is bool(spec["rerank"]), x
    assert x["scorer_zero"] is bool(spec["scorer_zero"]), x
    assert x["point_substrate"] is bool(spec["point_substrate"]), x
    assert x["goal_coordinates_used"] is bool(spec["oracle"]), x
    assert x["teacher_labels_used"] is False and x["navigation_outcomes_used"] is False, x
    assert x["v132_anywhere"] is False, x
    # a decision that is not object-class, and any control arm, must be bitwise bare
    if spec["expect_exact_bare"] or not x["active_class_object"]:
        assert x["ground_exact_native"] is True and x["ground_max_abs_delta"] == 0.0, x
    if spec["point_substrate"]:
        assert x["write_observation"]["disabled"] is True, x
        assert x["write_observation"]["max_applied"] == 0.0, x
    if spec["rerank"]:
        # the online delta must be the offline mix_delta, at the package's mix_scale
        assert x["mix_scale"] == spec["mix_scale"], x
        if not spec["scorer_zero"]:
            assert x["rerank_lambda"] == spec["rerank_lambda"], x
            assert x["scorer_sha256"] == (spec["scorer"] or {}).get("checkpoint_sha256"), x
            if x["active_class_object"] and spec["mix_scale"] == "standardized":
                # sigma is recorded per decision, so "was the validated lambda actually realised?"
                # is answerable from the audit alone rather than by reading the source
                assert x["rerank_sigma"] is not None and x["rerank_sigma"] > 0.0, x
        if x["active_class_object"] and float(spec["rerank_lambda"] or 0.0) == 0.0:
            assert x["rerank_delta_max_abs"] == 0.0, x
    if spec["oracle"]:
        assert x["oracle_radius_m"] == spec["oracle_radius_m"], x
        assert x["oracle_only_when_bare_wrong"] is bool(spec["oracle_only_when_bare_wrong"]), x
        in_radius = (x["oracle_nearest_distance_m"] is not None
                     and x["oracle_nearest_distance_m"] <= spec["oracle_radius_m"])
        suppressed = bool(x["oracle_suppressed_because_bare_already_right"])
        assert suppressed == bool(
            spec["oracle_only_when_bare_wrong"] and x["active_class_object"]
            and x["oracle_bare_distance_m"] is not None
            and x["oracle_bare_distance_m"] <= spec["oracle_radius_m"]), x
        assert (x["oracle_pick"] is not None) == (
            x["active_class_object"] and in_radius and not suppressed), x
        if x["oracle_pick"] is not None:
            assert x["final_object_argmax"] == x["oracle_pick"], x
    return x


def audit_by_identity(rows, arm, spec):
    out = collections.defaultdict(list)
    for x in rows:
        out[check_audit_row(x, arm, spec)["identity_sha256"]].append(x)
    return out


def check_record(x, arm, spec):
    k = x["identity_sha256"]
    assert x["status"] == "complete", (arm, k)
    assert x["policy"] == spec["policy"], (arm, k, x["policy"])
    assert x["shared_task_adapter"] is None, (arm, k)
    assert x.get("pcv_arm") == arm, (arm, k, x.get("pcv_arm"))
    assert x.get("oracle") is bool(spec["oracle"]), (arm, k)
    assert x.get("pcv_cheating_upper_bound") is bool(spec["oracle"]), (arm, k)
    assert x.get("pcv_confirmatory") is False, (arm, k)
    # THE flag: true exactly for an oracle arm, false for everything else
    assert x["official_goal_coordinates_passed_to_policy"] is bool(spec["oracle"]), (arm, k)
    # the low-level controller is never given goal coordinates, in any arm
    assert x["official_goal_coordinates_passed_to_low_level_controller"] is False, (arm, k)
    return x


def check_bare_source_record(x):
    """The reused E1 bare records: honest, and must stay honest."""
    assert x["status"] == "complete"
    assert x["policy"] == "mtu3d_baseline"
    assert x["official_goal_coordinates_passed_to_policy"] is False
    assert x["official_goal_coordinates_passed_to_low_level_controller"] is False
    assert "pcv_arm" not in x, "an E1 bare record must not carry a pcv arm stamp"
    return x


def read_jsonl(root, pattern):
    for f in sorted(Path(root).glob(pattern)):
        for line in f.open():
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def check_package(package: Path, *, require_complete=False):
    package = Path(package)
    cfg = json.loads((package / "package_config.json").read_text())
    report = {"package": str(package), "arms": {}, "confirmatory": False,
              "cheating_upper_bound_arms": [a for a, s in cfg["arms"].items() if s["oracle"]]}
    for arm, spec in cfg["arms"].items():
        if not spec["runs"]:
            src = spec.get("source")
            if src:
                n = sum(1 for x in read_jsonl(src["records_root"], src["records_glob"])
                        if x.get("status") == "complete" and check_bare_source_record(x))
                report["arms"][arm] = dict(runs=False, source_records=n)
            continue
        records = {}
        for x in read_jsonl(package / "runs" / arm, "*/rollout/records_*.jsonl"):
            if x.get("status") != "complete":
                continue
            check_record(x, arm, spec)
            records[x["identity_sha256"]] = x
        audits = audit_by_identity(read_jsonl(package / "runs" / arm, "*/actual_execution_audit.jsonl"),
                                   arm, spec)
        coverage, applied, changed, object_decisions = [], 0, 0, 0
        for k, x in records.items():
            rows = audits.get(k, [])
            coverage.append(len(rows) == int(x["decision_count"]))
            assert sorted(r["decision_index"] for r in rows) == list(range(len(rows))), (arm, k)
            applied += sum(bool(r["applied"]) for r in rows)
            changed += sum(bool(r["object_argmax_changed"]) for r in rows if r["object_argmax_changed"])
            object_decisions += sum(bool(r["active_class_object"]) for r in rows)
        if require_complete:
            assert len(records) == int(cfg["episode_count"]), (arm, len(records))
            assert all(coverage), arm
        report["arms"][arm] = dict(
            runs=True, records=len(records), audit_rows=sum(len(v) for v in audits.values()),
            audit_coverage_complete=(all(coverage) if coverage else None),
            object_class_decisions=object_decisions, arm_applied=applied,
            object_argmax_changed=changed, oracle=bool(spec["oracle"]),
            expect_exact_bare=bool(spec["expect_exact_bare"]))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--require-complete", action="store_true")
    a = p.parse_args()
    print(json.dumps(check_package(a.package, require_complete=a.require_complete), indent=2))
