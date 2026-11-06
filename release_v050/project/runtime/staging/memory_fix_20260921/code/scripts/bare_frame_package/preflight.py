"""CPU-only protocol/source preflight for a bare_frame E5/E6 package; writes new files only.

Pattern: publication/bare_e1_full983_20260918_r1/preflight.py.  Runs the unittest checks on the
scheduler / eligibility / order / look-gate / wrapper / statistics logic, then freezes
preregistration.json (draft + live SHA256 of code, weights, adapter, provenance, selection, order)
and cpu_preflight.json.  `python preflight.py --tests-only` runs the checks without writing.
"""
import ast, hashlib, json, os, shutil, subprocess, sys, time, unittest
from pathlib import Path

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import run_panel as r  # noqa: E402
import analyze_e6 as a6  # noqa: E402
import record_checks as rc  # noqa: E402


class Checks(unittest.TestCase):
    def test_config_arms(self):
        for arm in r.RUN_ARMS:
            spec = r.ARMS[arm]
            for g in r.ALLOWED_GPUS:
                out, e, s = r.config(arm, g, "test")
                self.assertEqual(e["OBJECTNAV_V26_TASK_ADAPTER"], ""); self.assertEqual(e["OBJECTNAV_V182B_BARE_ADAPTER"], "1")
                self.assertEqual(e["OBJECTNAV_V182B_EXPLORATORY"], "1" if r.EXPLORATORY else "0")
                self.assertIn('OBJECTNAV_V182B_EXPLORATORY', s); self.assertEqual(s.count('--allow-v182b-exploratory-provenance'), 1)  # launcher maps the env to the worker flag
                self.assertEqual(e["OBJECTNAV_V183_ACTIVE_CLASS_SAFE"], "1" if spec["v183"] else "0")
                self.assertEqual(bool(e["OBJECTNAV_V183_MECHANISM_REPORT"]), bool(spec["v183"]))
                self.assertEqual(e["OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152"], "1" if spec["shared_audit"] else "0")
                self.assertEqual(e["OBJECTNAV_V26_POINT_CONTROL"], spec["point_control"])
                self.assertEqual(e["OBJECTNAV_V26_MAX_STEPS"], "500"); self.assertEqual(e["OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE"], "defer_commit_until_translation")
                self.assertEqual(e["OBJECTNAV_V26_CUDA_VISIBLE_DEVICES"], str(g)); self.assertEqual(e["NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION"], "1")
                self.assertEqual(e["NAV3R_BARE_ARM"], arm); self.assertEqual(json.loads(e["NAV3R_BARE_ARM_SPEC"]), spec)
                self.assertNotIn("NAV3R_MATCHED_WRITE_DISABLED", e)
                self.assertEqual(s.count('--worker-script "$NAV3R_BARE_WORKER"'), 1)
                self.assertEqual(subprocess.run(["bash", "-n"], input=s, text=True, capture_output=True).returncode, 0)
                if spec["shared_audit"]: self.assertEqual(spec["point_control"], "none")  # launcher forbids audit with controls
            for g in (0, 1, 2, 3) + (() if r.EXPLORATORY else (4,)):
                with self.assertRaises(AssertionError): r.config(arm, g, "test")
        with self.assertRaises(AssertionError): r.config("bare", 5, "test")

    def test_selection(self):
        eps = r.episodes(); self.assertEqual(len(eps), r.N)
        self.assertEqual(len({e["identity_sha256"] for e in eps}), r.N)
        self.assertEqual(len({e["scene_id"] for e in eps}), r.CFG["scene_count"])

    def test_partition_and_order(self):
        order = r.identity_order(); self.assertEqual(sorted(order), list(range(r.N))); self.assertEqual(order, r.identity_order())
        flat = [j for c in r.chunks() for j in c]; self.assertEqual(flat, order)
        self.assertTrue(all(len(c) <= r.CHUNK for c in r.chunks()))
        if r.EXPERIMENT == "e6":
            eps = r.episodes(); scenes = {e["scene_id"] for e in eps}
            self.assertEqual(len({eps[i]["scene_id"] for i in order[:len(scenes)]}), len(scenes))  # first block covers every scene
            self.assertNotEqual(order, r.identity_order(seed=r.CFG["order_seed"] + 1))
            b = r.look_boundaries(); self.assertEqual(b[-1], r.N); self.assertTrue(all(x % r.CHUNK == 0 for x in b[:-1])); self.assertEqual(b, sorted(b))

    def test_jobs(self):
        js = r.jobs(); self.assertTrue(all(arm != "bare" for arm, _, _ in js))
        for arm in r.RUN_ARMS: self.assertEqual(sum(1 for a, _, _ in js if a == arm), len(r.chunks()))

    def test_resources(self):
        cards = [dict(gpu=0, free=80000, util=0), dict(gpu=4, free=60000, util=0), dict(gpu=5, free=60000, util=0), dict(gpu=6, free=2000, util=0), dict(gpu=7, free=30000, util=50)]
        if r.EXPLORATORY:
            # E5X: GPUs 4-7, GPU 4 (shared with another user's process) capped at ONE point job, others two.
            self.assertEqual(tuple(r.ALLOWED_GPUS), (4, 5, 6, 7)); self.assertEqual(r.PER_GPU_CAP, {4: 1, 5: 2, 6: 2, 7: 2})
            self.assertEqual([x["gpu"] for x in r.eligible(cards, [])], [4, 5, 7])
            self.assertEqual([x["gpu"] for x in r.eligible(cards, [4])], [5, 7])
            self.assertEqual([x["gpu"] for x in r.eligible(cards, [4, 5, 5])], [7])
            self.assertEqual(r.eligible(cards, [4, 5, 5, 7, 7]), [])
        else:
            self.assertEqual([x["gpu"] for x in r.eligible(cards, [])], [5, 7])
            self.assertEqual([x["gpu"] for x in r.eligible(cards, [5, 5])], [7])
            self.assertEqual(r.eligible(cards, [5, 5, 7, 7]), [])
            self.assertEqual(r.PER_GPU_CAP, {5: 2, 6: 2, 7: 2}); self.assertEqual(tuple(r.ALLOWED_GPUS), (5, 6, 7))
        self.assertEqual(r.MAX_PER_GPU, 2); self.assertEqual(r.MIN_FREE_MIB, 24576)

    def test_look_gate(self):
        if r.EXPERIMENT != "e6": self.assertTrue(r.dispatch_allowed(0, {})); return
        b = r.look_boundaries(); first_after = b[0] // r.CHUNK
        self.assertTrue(r.dispatch_allowed(first_after - 1, {})); self.assertFalse(r.dispatch_allowed(first_after, {}))
        self.assertTrue(r.dispatch_allowed(first_after, {1: {"decision": "continue"}}))
        self.assertFalse(r.dispatch_allowed(first_after, {1: {"decision": "stop_efficacy"}}))
        second = b[1] // r.CHUNK
        self.assertFalse(r.dispatch_allowed(second, {1: {"decision": "continue"}}))
        self.assertTrue(r.dispatch_allowed(second, {1: {"decision": "continue"}, 2: {"decision": "continue"}}))

    def test_statistics(self):
        vals = [(f"s{i % 6}", d) for i, d in enumerate([1, 0, 0, 1, -1, 0, 1, 1, 0, 0, -1, 1])]
        cr = a6.cluster_robust(vals); self.assertAlmostEqual(cr["delta"], 3 / 12); self.assertEqual(cr["clusters"], 6); self.assertTrue(0 < cr["p"] <= 1)
        self.assertEqual(a6.cluster_robust([("a", 0), ("b", 0), ("c", 0)])["p"], 1.0)
        bs = a6.scene_bootstrap(vals, 2000, 1); self.assertLessEqual(bs["ci95"][0], cr["delta"]); self.assertGreaterEqual(bs["ci95"][1], cr["delta"])
        e6 = r.CFG.get("e6", {"alphas": [0.0005, 0.014, 0.045], "futility_delta": {"1": -0.01, "2": 0.01}})
        d = a6.decide(1, 0.02, 0.0001, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "stop_efficacy"); self.assertTrue(d["binding"])
        d = a6.decide(1, -0.02, 0.0001, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "stop_harm")
        d = a6.decide(1, -0.02, 0.5, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "continue"); self.assertTrue(d["futility_advisory_nonbinding"]); self.assertFalse(d["binding"])
        d = a6.decide(2, 0.005, 0.02, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "continue"); self.assertTrue(d["futility_advisory_nonbinding"])
        d = a6.decide(2, 0.03, 0.013, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "stop_efficacy")
        d = a6.decide(3, 0.03, 0.046, e6["alphas"], e6["futility_delta"], 3); self.assertEqual(d["decision"], "final_no_boundary"); self.assertFalse(d["futility_advisory_nonbinding"])
        self.assertEqual(e6["alphas"], [0.0005, 0.014, 0.045])

    def test_analyze_e6_synthetic_look(self):
        if r.EXPERIMENT != "e6": return
        import random as _random
        eps = r.episodes(); order = r.identity_order(); keys = [eps[i]["identity_sha256"] for i in order[:r.look_boundaries()[0]]]
        rng = _random.Random(7); treat = {}; control = {}
        for i in order[:r.look_boundaries()[0]]:
            e = eps[i]; k = e["identity_sha256"]
            base = dict(identity_sha256=k, scene_id=e["scene_id"], status="complete", initial_dtg_m=5.0, path_length_m=6.0, soft_spl=0.3, collisions=1)
            control[k] = dict(base, stop_called=True, final_dtg_m=0.1 if rng.random() < 0.30 else 2.0)
            treat[k] = dict(base, stop_called=True, final_dtg_m=0.1 if rng.random() < 0.34 else 2.0)
        res = a6.analyze(1, 300, 1, treat, control, keys, checks=False)  # synthetic rows: no provenance checks
        self.assertEqual(res["n"], r.look_boundaries()[0]); self.assertEqual(len(a6.look_keys(1)), r.look_boundaries()[0])
        self.assertIsNone(res["record_checks"])
        with self.assertRaises((AssertionError, FileNotFoundError, KeyError)):
            a6.analyze(1, 10, 1, treat, control, keys)  # binding path: synthetic rows fail the provenance checks
        prim = res["endpoints"]["StopSR025"]; self.assertAlmostEqual(prim["delta"], res["treat"]["StopSR025"] - res["control"]["StopSR025"])
        self.assertIn(res["decision"]["decision"], {"continue", "stop_efficacy", "stop_harm"}); self.assertEqual(res["decision"]["nominal_alpha"], 0.0005)
        self.assertEqual(len(a6.look_keys(3)), r.N)
        with self.assertRaises(SystemExit): a6.analyze(1, 10, 1, {}, control, keys, checks=False)  # missing treat rows -> not ready

    def test_wrapper(self):
        src = (P / "worker_entry.py").read_text(); anchor = 'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))'
        self.assertEqual(src.count(anchor), 1)
        for arm in r.RUN_ARMS:
            env = dict(os.environ, NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(r.ARMS[arm], sort_keys=True))
            ns = {"__file__": str(P / "worker_entry.py"), "ast": ast}
            saved = dict(os.environ); os.environ.update(env)
            try: exec(compile(src.replace(anchor, "ast.parse(text)"), "<preflight-wrapper>", "exec"), ns)
            finally: os.environ.clear(); os.environ.update(saved)
            tree = ast.parse(ns["text"]); names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            self.assertIn("stage2_runner", names)

    def test_record_checks(self):
        prov = dict(adapter_checkpoint_sha256="adp")
        spec = dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="none", v183=True, shared_audit=True, write_disabled=False, expect_exact_bare=False)
        rec = dict(identity_sha256="k1", status="complete", policy="nav3r_zplusm_mtu3d", shared_task_adapter=None, point_adapter_kind="candidate_local_v182",
                   point_adapter_checkpoint_sha256="adp", candidate_local_control_mode="none", maximum_episode_steps=500, initial_scan_steps=12, decision_count=2,
                   official_goal_coordinates_passed_to_policy=False, official_goal_coordinates_passed_to_low_level_controller=False,
                   v182_runtime_acceptance=dict(schema=rc.V182B_ACCEPTANCE_SCHEMA, pipeline_smoke_only=False, adapter_sha256="adp", shared_task_adapter_sha256=None, reference_frame="bare_mtu3d"),
                   v183_runtime_acceptance=dict(schema=rc.V183B_ACCEPTANCE_SCHEMA, pipeline_smoke_only=False, bound_adapter_sha256="adp"))
        row = dict(schema="nav3r-bare-frame-nav-audit/v1", arm="nav3r_new", identity_sha256="k1", decision_index=0, arbitration_enabled=True, point_control="none",
                   fusion_active=True, point_decision_argmax_changed=False, final_decision_exact_native=True, final_ground_exact_native=False,
                   **{k: True for k in rc.AUDIT_INVARIANTS})
        rows = [row, dict(row, decision_index=4, point_decision_argmax_changed=True)]
        summary = rc.check_arm("nav3r_new", spec, {"k1": rec}, ["k1"], rows, prov)
        self.assertEqual(summary["audit_rows"], 2)
        # exploratory (E5X) labelling: required exactly when the package/provenance is exploratory, refused otherwise
        xprov = dict(prov, exploratory=True); xspec = dict(spec, exploratory=True)
        xacc = dict(rec["v182_runtime_acceptance"], exploratory_best_seed=True, confirmatory=False, selected_by="exploratory_best_seed")
        xv183 = dict(rec["v183_runtime_acceptance"], exploratory_best_seed=True, confirmatory=False)
        xrec = dict(rec, v182_runtime_acceptance=xacc, v183_runtime_acceptance=xv183)
        xrows = [dict(x, exploratory_best_seed=True, confirmatory=False) for x in rows]
        self.assertEqual(rc.check_arm("nav3r_new", xspec, {"k1": xrec}, ["k1"], xrows, xprov)["audit_rows"], 2)
        for bad_args in ((xspec, xrec, rows, xprov), (xspec, rec, xrows, xprov), (spec, xrec, xrows, prov), (spec, rec, xrows, prov), (xspec, xrec, xrows, prov),
                         (xspec, dict(xrec, v183_runtime_acceptance=rec["v183_runtime_acceptance"]), xrows, xprov),
                         (xspec, dict(xrec, v182_runtime_acceptance=dict(xacc, confirmatory=True)), xrows, xprov)):
            with self.assertRaises(AssertionError): rc.check_arm("nav3r_new", bad_args[0], {"k1": bad_args[1]}, ["k1"], bad_args[2], bad_args[3])
        self.assertEqual(rc.decision_disagreement(rc.audit_by_identity(rows, "nav3r_new", spec), ["k1"])["changed"], 1)
        for bad in (dict(rec, shared_task_adapter="x"), dict(rec, point_adapter_checkpoint_sha256="other"), dict(rec, policy="mtu3d_baseline"),
                    dict(rec, v182_runtime_acceptance=dict(rec["v182_runtime_acceptance"], pipeline_smoke_only=True)),
                    dict(rec, v183_runtime_acceptance=dict(rec["v183_runtime_acceptance"], bound_adapter_sha256="other")),
                    dict(rec, candidate_local_control_mode="ptv3_backbone_zero"), dict(rec, decision_count=3)):
            with self.assertRaises(AssertionError): rc.check_arm("nav3r_new", spec, {"k1": bad}, ["k1"], rows, prov)
        with self.assertRaises(AssertionError): rc.check_arm("nav3r_new", spec, {"k1": rec}, ["k1"], rows[:1], prov)
        with self.assertRaises(AssertionError): rc.check_arm("nav3r_new", spec, {"k1": rec}, ["k1"], [dict(row, task_adapter_absent=False)] + rows[1:], prov)
        exact = dict(spec, expect_exact_bare=True, write_disabled=True)
        with self.assertRaises(AssertionError): rc.audit_by_identity(rows, "nav3r_new", exact)  # final_ground_exact_native False
        good = [dict(x, final_ground_exact_native=True) for x in rows]
        self.assertTrue(rc.exact_bare_audit(rc.audit_by_identity(good, "nav3r_new", exact), ["k1"])["all_exact"])
        bare = dict(identity_sha256="k1", status="complete", policy="mtu3d_baseline", shared_task_adapter=None, point_adapter_kind=None, maximum_episode_steps=500, initial_scan_steps=12,
                    official_goal_coordinates_passed_to_policy=False, official_goal_coordinates_passed_to_low_level_controller=False)
        self.assertEqual(rc.check_bare_arm({"k1": bare}, ["k1"])["records"], 1)
        with self.assertRaises(AssertionError): rc.check_bare_arm({"k1": dict(bare, policy="nav3r_zplusm_mtu3d")}, ["k1"])

    def test_audit_failure_is_typed(self):
        self.assertTrue(issubclass(r.AuditFailure, AssertionError))
        self.assertFalse(r.PIPELINE_SMOKE and not r.CFG.get("pipeline_smoke_only"))

    def test_exploratory_marking(self):
        """E5X packages are self-labelling everywhere; confirmatory packages carry no exploratory marking."""
        draft = json.loads((P / "preregistration_draft.json").read_text()); prov_file = json.loads(Path(r.PROV["file"]).read_text())
        src = (P / "worker_entry.py").read_text(); self.assertIn("allow_v182b_exploratory_provenance", src)
        if r.EXPLORATORY:
            self.assertEqual(r.CFG["role"], "exploratory_best_seed_panel"); self.assertIs(r.CFG["confirmatory"], False)
            self.assertTrue(str(r.CFG["not_confirmatory_banner"]).startswith("NOT_CONFIRMATORY"))
            self.assertEqual(draft["experiment_id"], "E5X"); self.assertIs(draft["exploratory"], True); self.assertIs(draft["confirmatory"], False)
            self.assertEqual(draft["claim_support"], "none"); self.assertIn("cannot support any claim", draft["purpose"].lower())
            self.assertIs(draft["screening_rule_nonbinding"]["binding"], False); self.assertIs(r.CFG["e5"]["screening_rule"]["binding"], False)
            self.assertTrue(all(g["binding"] for g in draft["hard_gates"].values()))
            self.assertTrue(all(g["binding"] is False for g in draft.get("descriptive_statistics", {}).values()))
            self.assertIs(prov_file["exploratory"], True); self.assertIs(prov_file["confirmatory"], False); self.assertEqual(prov_file["selected_by"], "exploratory_best_seed")
            self.assertEqual(prov_file["preregistered_median_seed"], r.CFG["preregistered_median_seed"]); self.assertNotEqual(prov_file["selected_seed"], None)
            self.assertTrue(all(r.ARMS[a].get("exploratory") is True for a in r.RUN_ARMS)); self.assertIs(r.PROV["exploratory"], True)
            self.assertTrue(P.name.startswith("bare_e5x_panel66_") or "bare_dryrun_pkg" in P.name)
            self.assertIn("NOT_CONFIRMATORY", (P / "README_ZH.md").read_text())
        else:
            self.assertFalse(r.CFG.get("exploratory")); self.assertIsNot(prov_file.get("exploratory"), True); self.assertNotIn("screening_rule", r.CFG["e5"])
            self.assertTrue(all(not r.ARMS[a].get("exploratory") for a in r.RUN_ARMS)); self.assertFalse(r.PROV.get("exploratory"))
            self.assertNotEqual(draft.get("experiment_id"), "E5X")

    def test_decision_change_gate_mode(self):
        """E3_DECISIONS r5: hard (default) keeps the 2 % online disagreement gate; descriptive (exploratory
        descriptive-mode provenance only) enforces final_decision_exact_native == 100 % of audited decisions
        of every v183 arm and records the disagreement rate descriptively (offline E4 reference frozen)."""
        g = r.CFG["e5"]["hard_gates"]; mode = g.get("decision_change_gate_mode", "hard")
        draft = json.loads((P / "preregistration_draft.json").read_text()); prov_file = json.loads(Path(r.PROV["file"]).read_text())
        self.assertIn(mode, ("hard", "descriptive")); self.assertEqual(mode, prov_file.get("decision_change_gate_mode", "hard"))
        self.assertEqual(r.CFG.get("decision_change_gate_mode", "hard"), mode); self.assertEqual(r.PROV.get("decision_change_gate_mode", "hard"), mode)
        self.assertIn("decision_exact_native_audit", (P / "analyze_e5.py").read_text())
        v183_arms = [a for a in r.RUN_ARMS if r.ARMS[a]["v183"]]
        if mode == "descriptive":
            self.assertTrue(r.EXPLORATORY, "descriptive mode is exploratory-only")
            self.assertEqual(draft["decision_change_gate_mode"], "descriptive"); self.assertTrue(str(draft.get("decision_change_gate_reason") or "").strip())
            self.assertIn("decision_exact_native", draft["hard_gates"]); self.assertNotIn("decision_disagreement", draft["hard_gates"])
            self.assertIs(draft["hard_gates"]["decision_exact_native"]["binding"], True); self.assertEqual(draft["hard_gates"]["decision_exact_native"]["arms"], v183_arms)
            self.assertIs(draft["descriptive_statistics"]["decision_disagreement"]["binding"], False)
            self.assertEqual(g["decision_exact_native_arms"], v183_arms); self.assertIs(g["decision_disagreement_enforced"], False)
            d = g["decision_disagreement_descriptive"]; self.assertIs(d["enforced"], False); self.assertEqual(d["preregistered_threshold_not_enforced"], 0.02)
            self.assertEqual(d["offline_reference"]["deployed_decision_exact_baseline_rate"], 1.0); self.assertEqual(d["offline_reference"]["preregistered_threshold"], 0.02)
            mech = json.loads(Path(r.PROV["mechanism_report"]).read_text()); agg = json.loads(Path(r.PROV["aggregate_report"]).read_text())
            for art in (mech, agg, prov_file):
                self.assertEqual(art["decision_change_gate_mode"], "descriptive"); self.assertEqual(art["decision_change_gate_reason"], r.CFG["decision_change_gate_reason"])
            self.assertEqual(d["offline_reference"]["value"], mech["decision_change_gate"]["value"]); self.assertEqual(d["offline_reference"]["mechanism_report_sha256"], r.PROV["mechanism_report_sha256"])
            self.assertIs(mech["mechanism_acceptance"]["deployed_decision_exact_baseline_every_record"], True); self.assertIs(mech["preregistered_gate_results"]["deployed_decision_exact_baseline_every_record"], True)
            self.assertIs(mech["decision_change_gate"]["enforced"], False); self.assertEqual(mech["preregistered_gates"]["maximum_decision_prediction_change_rate_from_decision_4"], 0.02)
            self.assertIn("r5", str(draft["seed_selection"]["integrity_binding_checks_kept"])); self.assertIn("Decision", (P / "README_ZH.md").read_text())
        else:
            self.assertIn("decision_disagreement", draft["hard_gates"]); self.assertNotIn("decision_exact_native", draft["hard_gates"]); self.assertNotIn("descriptive_statistics", draft)
            self.assertEqual(g["max_decision_disagreement_rate_from_4"], 0.02); self.assertNotIn("decision_exact_native_arms", g); self.assertNotIn("decision_disagreement_descriptive", g)
            self.assertNotEqual(prov_file.get("decision_change_gate_mode"), "descriptive")
        # the audit-based gate itself
        spec = dict(runs=True, policy="nav3r_zplusm_mtu3d", point_control="none", v183=True, shared_audit=True, write_disabled=False, expect_exact_bare=False)
        row = dict(schema="nav3r-bare-frame-nav-audit/v1", arm="nav3r_new", identity_sha256="k1", decision_index=0, arbitration_enabled=True, point_control="none",
                   fusion_active=True, point_decision_argmax_changed=True, final_decision_exact_native=True, final_ground_exact_native=False, **{k: True for k in rc.AUDIT_INVARIANTS})
        rows = [row, dict(row, decision_index=4), dict(row, decision_index=5, point_decision_argmax_changed=False)]
        audit = rc.audit_by_identity(rows, "nav3r_new", spec)
        d = rc.decision_exact_native_audit(audit, ["k1"]); self.assertEqual((d["decisions"], d["exact"], d["rate"], d["all_exact"]), (3, 3, 1.0, True))
        self.assertEqual(rc.decision_exact_native_audit(audit, ["missing"])["all_exact"], False)
        self.assertEqual(rc.decision_disagreement(audit, ["k1"]), dict(decisions=2, changed=1, rate=0.5))  # descriptive readout, not a gate in descriptive mode
        with self.assertRaises(AssertionError):  # a v183 arm row whose published Decision is not native never passes the audit
            rc.audit_by_identity([dict(row, final_decision_exact_native=False)], "nav3r_new", spec)
        no_v183 = dict(spec, v183=False); loose = rc.audit_by_identity([dict(row, arbitration_enabled=False, final_decision_exact_native=False)], "nav3r_new", no_v183)
        self.assertEqual(rc.decision_exact_native_audit(loose, ["k1"]), dict(decisions=1, exact=0, rate=0.0, all_exact=False))

    def test_e5_tolerance_preregistered(self):
        g = r.CFG["e5"]["hard_gates"]
        if g["exact_bare_arms"] and not r.CFG.get("allow_synthetic_provenance") and not r.PIPELINE_SMOKE:
            self.assertIsNotNone(g["exact_bare_stopsr_tolerance_pp"], "E5 secondary tolerance must be preregistered (make_bare_frame_nav_package.py --exact-bare-tolerance-pp)")
            self.assertNotIn("TO_BE_PREREGISTERED", str(g["exact_bare_stopsr_tolerance_basis"]))
        self.assertIn("bitwise", g["exact_bare_primary"])

    def test_no_training(self):
        for name in ("worker_entry.py", "writeoff_control.py", "run_panel.py"):
            s = (P / name).read_text(); self.assertNotIn(".backward(", s); self.assertNotIn("optimizer", s)

    def test_provenance(self):
        prov = r.PROV
        for key in ("adapter_report", "aggregate_report", "adapter_checkpoint"):
            self.assertTrue(Path(prov[key]).is_file(), prov[key]); self.assertEqual(r.sha(prov[key]), prov[key + "_sha256"])
        if any(r.ARMS[a]["v183"] for a in r.RUN_ARMS):
            self.assertTrue(Path(prov["mechanism_report"]).is_file()); self.assertEqual(r.sha(prov["mechanism_report"]), prov["mechanism_report_sha256"])
        self.assertEqual(prov["reference_frame"], "bare_mtu3d"); self.assertIsNone(prov["shared_task_adapter_sha256"])
        if not (r.CFG.get("allow_synthetic_provenance") or r.PIPELINE_SMOKE):
            self.assertFalse(prov.get("synthetic_fixture")); self.assertFalse(prov.get("pipeline_smoke_only"))
        if r.PIPELINE_SMOKE: self.assertTrue(prov.get("pipeline_smoke_only"))  # a smoke package carries only smoke provenance
        for f in ("scripts/mtu3d_objectnav_worker.py", "scripts/run_mtu3d_objectnav_ab.py", "scripts/run_objectnav_v26_eval_h100.sh", "nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py"):
            self.assertEqual(r.sha(r.C / f), r.CFG["code_sha256"][f], f)
        text = (r.C / "scripts/mtu3d_objectnav_worker.py").read_text(); self.assertIn("--allow-v182b-bare-adapter", text); self.assertIn("--allow-v182b-exploratory-provenance", text)
        self.assertIn("OBJECTNAV_V182B_EXPLORATORY", (r.C / "scripts/run_objectnav_v26_eval_h100.sh").read_text())


def run_tests():
    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))


def main():
    tests_only = "--tests-only" in sys.argv[1:]
    sel = P / r.CFG["selection_file"]
    if not sel.exists(): shutil.copyfile(r.CFG["selection_source"], sel)
    assert r.sha(sel) == r.CFG["selection_sha256"]
    tests = run_tests(); assert tests.wasSuccessful()
    if tests_only: print(json.dumps(dict(passed=True, tests=tests.testsRun, tests_only=True))); return
    assert not r.PIPELINE_SMOKE, "a pipeline-smoke package never gets a preregistration (tests-only)"
    assert not r.CFG.get("allow_synthetic_provenance"), "synthetic provenance never gets a preregistration (tests-only)"
    assert not (P / "preregistration.json").exists() and not (P / "cpu_preflight.json").exists()
    # created_before_any_navigation is VERIFIED, not declared: no record, audit row or shard dir may exist.
    navigated = sorted(str(p) for p in (P / "runs").rglob("*") if p.is_file()) if (P / "runs").exists() else []
    assert not navigated, f"runs/ already holds files; preregistration must precede any navigation: {navigated[:3]}"
    assert not (P / "controller_logs").exists() or not any((P / "controller_logs").iterdir()), "controller_logs is not empty"
    assert not (P / "scheduler_status.json").exists() and not (P / "scheduler.lock").exists()
    sources = [P / n for n in ("run_panel.py", "worker_entry.py", "writeoff_control.py", "preflight.py", "analyze_e5.py", "analyze_e6.py", "record_checks.py", "measure_bare_noise_floor.py", "package_config.json")]
    sources += [r.C / f for f in r.CFG["code_sha256"]]
    hashes = {str(p): r.sha(p) for p in sources}
    weights = [r.R / "mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin", r.R / "mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin",
               r.R / "ptv3/checkpoints/sonata.pth", r.R / "zplusm/checkpoints/model.safetensors", r.R / "fastsam/checkpoints/FastSAM-x.pt", Path(r.PROV["adapter_checkpoint"])]
    prov_files = {r.PROV[k]: r.PROV[k + "_sha256"] for k in ("adapter_report", "aggregate_report", "adapter_checkpoint") if r.PROV.get(k)}
    if r.PROV.get("mechanism_report"): prov_files[r.PROV["mechanism_report"]] = r.PROV["mechanism_report_sha256"]
    draft = json.loads((P / "preregistration_draft.json").read_text())
    bare_src = r.ARMS["bare"]["source"]; bare_done = r.complete("bare")
    prereg = dict(draft, created=time.time(), created_before_any_navigation=True, created_before_any_navigation_verified_by="preflight.py: runs/ empty, controller_logs empty, no scheduler status/lock",
                  exploratory=r.EXPLORATORY, confirmatory=not r.EXPLORATORY, not_confirmatory_banner=r.CFG.get("not_confirmatory_banner"), role=r.CFG.get("role"),
                  decision_change_gate_mode=r.CFG.get("decision_change_gate_mode", "hard"), decision_change_gate_reason=r.CFG.get("decision_change_gate_reason"),
                  allowed_gpus=list(r.ALLOWED_GPUS), max_point_jobs_per_gpu={str(g): c for g, c in r.PER_GPU_CAP.items()},
                  code_sha256=hashes, weight_sha256={str(p): r.sha(p) for p in weights},
                  provenance_sha256=prov_files, selection_sha256=r.sha(sel), identity_order=r.identity_order(),
                  identity_order_sha256=hashlib.sha256(json.dumps(r.identity_order()).encode()).hexdigest(),
                  bare_arm_source=dict(bare_src, complete_for_selection=len(bare_done), required=r.N),
                  cpu_preflight_tests=tests.testsRun)
    for name, data in [("preregistration.json", prereg), ("cpu_preflight.json", dict(passed=True, tests=tests.testsRun, code_sha256=hashes))]:
        with (P / name).open("x") as f: json.dump(data, f, indent=2)
    print(json.dumps(dict(passed=True, tests=tests.testsRun, selection_sha256=prereg["selection_sha256"], identity_order_sha256=prereg["identity_order_sha256"],
                          bare_complete_for_selection=len(bare_done), required=r.N), indent=2))


if __name__ == "__main__": main()
