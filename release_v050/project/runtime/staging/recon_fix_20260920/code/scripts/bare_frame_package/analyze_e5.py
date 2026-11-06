"""E5 66-panel analysis: every arm vs the bare arm (E1 records) on the balanced66 identities.

Interim (default): descriptive, read-only.  --final: audit every decision row, apply the preregistered
hard gates, paired scene-cluster bootstrap deltas vs bare, write final_results/ once.

Preregistered hard gates (package_config.json -> e5.hard_gates):
  * exact-bare PRIMARY: every decision of writeoff_new / ptv3_zero_new is bitwise equal to the native
    bare MTU3D output inside the E5 process (audit rows final_ground_exact_native and
    final_decision_exact_native all true, audit coverage 100 %);
  * exact-bare SECONDARY: |StopSR025(arm) - StopSR025(E1 bare)| on the same identities <= the
    preregistered tolerance (exact_bare_stopsr_tolerance_pp, no default; E1 is a different process);
  * nav3r_new / nav3r_new_no_v183 Decision-class disagreement at decision index >= 4 (point-branch
    Decision argmax != native Decision argmax, fusion active) must be <= 2 % of such decisions;
  * every record passes the shared provenance checks and every audit row passes the wrapper
    invariants with the audit count equal to the record's decision_count (record_checks.py).

E5X (package_config.exploratory, NOT confirmatory): every output carries the NOT_CONFIRMATORY banner,
exploratory=true / confirmatory=false, and the §5 screening rule is reported as a NON-binding readout.

Decision-change gate mode (e5.hard_gates.decision_change_gate_mode, E3_DECISIONS r5): "hard" (default) keeps
the 2 % disagreement gate above; "descriptive" (exploratory packages built from descriptive-mode provenance)
replaces it with the HARD gate final_decision_exact_native == 100 % of the audited decisions of every v183
arm and reports the t>=4 point-branch disagreement rate descriptively (online audit rows next to the
offline E4 reference frozen in the package config), never as a gate.
"""
import argparse, json, time
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import run_panel as r  # noqa: E402
import record_checks as rc  # noqa: E402
from analyze_e6 import FIELDS, PRIMARY, cluster_robust, metric, paired_values, scene_bootstrap, score  # noqa: E402


def audit_by_identity(arm):
    return rc.audit_by_identity(r.audit_rows(arm), arm, r.ARMS[arm])


decision_disagreement = rc.decision_disagreement


def main(final=False):
    cfg = r.CFG; e5 = cfg["e5"]; gates = e5["hard_gates"]
    eps = r.episodes(); expected = [e["identity_sha256"] for e in eps]
    rows = {arm: r.complete(arm) for arm in cfg["arm_order"]}
    bare = rows["bare"]
    exploratory = bool(cfg.get("exploratory"))
    gate_mode = gates.get("decision_change_gate_mode", "hard"); descriptive = gate_mode == "descriptive"
    assert not descriptive or exploratory, "descriptive Decision-change gate mode is exploratory-only (E3_DECISIONS r5)"
    result = dict(schema="nav3r-bare-frame-e5-results/v1", created=time.time(), complete=final, episodes=len(expected),
                  **(dict(not_confirmatory_banner=cfg["not_confirmatory_banner"], role=cfg["role"], exploratory=True, confirmatory=False, claim_support="none",
                          exploratory_reason=cfg["exploratory_reason"], preregistered_median_seed=cfg["preregistered_median_seed"]) if exploratory else {}),
                  decision_change_gate_mode=gate_mode,
                  success_rule="stop_called AND final_dtg_m<=0.25", estimator="episode-weighted", metric_order=FIELDS, arms={})
    reps = int(e5["bootstrap_replicates"]) if final else 10000; seed = int(e5["bootstrap_seed"])
    for arm in cfg["arm_order"]:
        keys = [k for k in expected if k in rows[arm]]
        entry = dict(complete=len(keys), scenes=len({rows[arm][k]["scene_id"] for k in keys}))
        if keys: entry["score"] = score(rows[arm], keys)
        common = [k for k in keys if k in bare]
        entry["common_with_bare"] = len(common)
        if arm != "bare" and common:
            entry["bare_on_common"] = score(bare, common); entry["arm_on_common"] = score(rows[arm], common)
            entry["paired_vs_bare"] = {}
            for f in FIELDS:
                vals = paired_values(rows[arm], bare, common, f)
                entry["paired_vs_bare"][f] = dict(cluster_robust(vals), bootstrap=scene_bootstrap(vals, reps, seed + FIELDS.index(f)) if (final or len(common) >= 20) else None)
            entry["arm_only_success"] = sum(int(metric(rows[arm][k])[PRIMARY] > metric(bare[k])[PRIMARY]) for k in common)
            entry["bare_only_success"] = sum(int(metric(rows[arm][k])[PRIMARY] < metric(bare[k])[PRIMARY]) for k in common)
            entry["per_identity_success_agreement"] = sum(int(metric(rows[arm][k])[PRIMARY] == metric(bare[k])[PRIMARY]) for k in common)
        if cfg["arms"][arm]["runs"]:
            audit = audit_by_identity(arm); entry["audit_rows"] = sum(map(len, audit.values()))
            entry["decision_disagreement_from_4"] = decision_disagreement(audit, keys)
            if cfg["arms"][arm]["v183"]:
                entry["final_decision_exact_native"] = rc.decision_exact_native_audit(audit, keys)
        result["arms"][arm] = entry
    if not final:
        print(json.dumps(result, indent=2)); return
    status = json.loads((r.P / "scheduler_status.json").read_text()); assert status["status"] == "complete"
    pre = json.loads((r.P / "preregistration.json").read_text())
    assert all(r.sha(p) == h for p, h in pre["code_sha256"].items())
    assert all(r.sha(p) == h for p, h in pre["provenance_sha256"].items())
    result["record_checks"] = {}
    for arm in r.RUN_ARMS:
        assert set(rows[arm]) == set(expected), arm
        result["record_checks"][arm] = rc.check_arm(arm, cfg["arms"][arm], rows[arm], expected, r.audit_rows(arm), cfg["provenance"])
    result["record_checks"]["bare"] = rc.check_bare_arm(bare, expected)
    gate_results = {}
    tol = gates["exact_bare_stopsr_tolerance_pp"]
    assert tol is not None, "exact_bare_stopsr_tolerance_pp was never preregistered (package generated without --exact-bare-tolerance-pp)"
    tol = float(tol)
    for arm in gates["exact_bare_arms"]:
        primary = rc.exact_bare_audit(audit_by_identity(arm), expected)
        gate_results[f"{arm}_bitwise_exact_bare_every_decision"] = dict(primary, passed=primary["all_exact"], rule="primary")
        diff = 100 * (result["arms"][arm]["arm_on_common"][PRIMARY] - result["arms"][arm]["bare_on_common"][PRIMARY])
        gate_results[f"{arm}_stopsr_within_tolerance_of_e1_bare"] = dict(diff_pp=diff, tolerance_pp=tol, tolerance_basis=gates.get("exact_bare_stopsr_tolerance_basis"),
            passed=abs(diff) <= tol, rule="secondary", per_identity_agreement=result["arms"][arm]["per_identity_success_agreement"], n=result["arms"][arm]["common_with_bare"])
    if descriptive:
        # E3_DECISIONS r5: HARD gate = deployed Decision bitwise native on every audited decision of every v183 arm;
        # the point-branch disagreement rate is RECORDED (online audit rows + offline E4 reference), never enforced.
        for arm in gates["decision_exact_native_arms"]:
            d = rc.decision_exact_native_audit(audit_by_identity(arm), expected)
            gate_results[f"{arm}_final_decision_exact_native_every_decision"] = dict(d, passed=d["all_exact"], rule=gates["decision_exact_native_rule"])
        spec = gates["decision_disagreement_descriptive"]
        result["decision_disagreement_descriptive"] = {
            arm: dict(online=result["arms"][arm].get("decision_disagreement_from_4"), online_source="worker audit rows (point_decision_argmax_changed, decision_index >= 4, fusion active)",
                      offline_reference=spec["offline_reference"], preregistered_threshold_not_enforced=spec["preregistered_threshold_not_enforced"], enforced=False,
                      readout="descriptive only (E3_DECISIONS r5): v183 rejects exactly these decisions; the deployed Decision is the bare baseline (see the hard gate above)")
            for arm in spec["arms"]}
    else:
        for arm in gates["decision_disagreement_arms"]:
            d = result["arms"][arm]["decision_disagreement_from_4"]
            gate_results[f"{arm}_decision_disagreement_from_4"] = dict(d, limit=gates["max_decision_disagreement_rate_from_4"], passed=d["rate"] <= gates["max_decision_disagreement_rate_from_4"])
    result["hard_gates"] = dict(gate_results, all_passed=all(v["passed"] for v in gate_results.values()))
    if exploratory:
        rule = e5["screening_rule"]; assert rule["binding"] is False
        delta_pp = 100 * result["arms"][rule["arm"]]["paired_vs_bare"][PRIMARY]["delta"]
        result["screening_rule_nonbinding"] = dict(rule, delta_pp=delta_pp, at_or_below_stop_threshold=delta_pp <= rule["stop_at_or_below_pp"],
                                                   readout="informational only: NOT a decision; the lead decides whether to continue; no claim in either direction")
    result["sources"] = [dict(path=str(p), sha256=r.sha(p)) for arm in r.RUN_ARMS for p in sorted((r.P / "runs" / arm).glob("*/rollout/records_*.jsonl"))]
    dest = r.P / "final_results"; dest.mkdir(exist_ok=False)
    (dest / "summary.json").write_text(json.dumps(result, indent=2))
    md = ([f"# E5X bare_frame 66-panel EXPLORATORY results (NOT CONFIRMATORY)", "", f"**{cfg['not_confirmatory_banner']}**", "",
           f"Exploratory best-seed panel (seed {cfg['provenance']['selected_seed']}, preregistered median seed {cfg['preregistered_median_seed']} failed the offline gate); supports no claim; exists only to decide whether to continue.", ""]
          if exploratory else ["# E5 bare_frame 66-panel formal results", ""]) + ["Strict success = STOP and DTG <= 0.25 m, episode-weighted; bare arm = E1 records on the same 66 identities.", "",
          "| arm | success | StopSR025 | StopSPL025 | DTG(m) | dStopSR025 vs bare (pp) | 95% CI (pp) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in cfg["arm_order"]:
        e = result["arms"][arm]; s = e.get("score", {})
        if arm == "bare": md.append(f"| bare (E1) | {s.get('success')}/{e['complete']} | {100*s.get(PRIMARY,0):.3f}% | {s.get('StopSPL025',0):.4f} | {s.get('DTG',0):.3f} | - | - |"); continue
        pv = e["paired_vs_bare"][PRIMARY]; ci = pv["bootstrap"]["ci95"]
        md.append(f"| {arm} | {s.get('success')}/{e['complete']} | {100*s.get(PRIMARY,0):.3f}% | {s.get('StopSPL025',0):.4f} | {s.get('DTG',0):.3f} | {100*pv['delta']:+.3f} | [{100*ci[0]:+.3f}, {100*ci[1]:+.3f}] |")
    md += ["", "## Hard gates", ""] + [f"- {k}: {'PASS' if v['passed'] else 'FAIL'} ({json.dumps({kk: vv for kk, vv in v.items() if kk != 'passed'})})" for k, v in gate_results.items()]
    if descriptive:
        md += ["", "## Decision-change rate (DESCRIPTIVE, not a gate; E3_DECISIONS r5)", ""]
        for arm, d in result["decision_disagreement_descriptive"].items():
            on = d["online"] or {}; off = d["offline_reference"] or {}
            md.append(f"- {arm}: online (audit rows, t>=4, fusion active) {on.get('changed')}/{on.get('decisions')} = {100*float(on.get('rate') or 0):.2f} %; "
                      f"offline E4 reference {100*float(off.get('value') or 0):.2f} % ({off.get('changed_rows_from_decision_4')}/{off.get('rows_from_decision_4')}); "
                      f"preregistered offline threshold {100*float(d['preregistered_threshold_not_enforced']):.0f} % NOT enforced; hard gate = final_decision_exact_native 100 % (above)")
    if exploratory:
        s = result["screening_rule_nonbinding"]
        md += ["", "## §5 screening rule (recorded, NON-binding)", "", f"- {s['rule']}", f"- nav3r_new - bare StopSR025 = {s['delta_pp']:+.3f} pp; at/below stop threshold: {s['at_or_below_stop_threshold']}; {s['readout']}",
               "", f"**{cfg['not_confirmatory_banner']}**"]
    else:
        md += ["", "Descriptive panel with preregistered gates; no superiority claim beyond the preregistration; E6 is the confirmatory paired-sequential test."]
    (dest / "REPORT.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--final", action="store_true"); a = p.parse_args(); main(a.final)
