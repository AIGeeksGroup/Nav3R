"""CPU-only preflight for the E7 bare-route package: unit tests + preregistration freeze (new files only).

  python preflight.py --tests-only   # unittest checks, nothing written
  python preflight.py                # checks, then writes preregistration.json + cpu_preflight.json (once)

Pattern: publication/bare_e1_full983_20260918_r1/preflight.py.  Nothing is launched here.  The
freeze verifies that no route was run (runs/, smoke_runs/, controller_logs/ empty; no scheduler
lock/status), that the package snapshot equals its pins and that the live staging code has not
drifted from the pins, then records the package files (package_sha256) and the live code (code_sha256).
"""
import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import run_routes as r  # noqa: E402
import e7_support as e7  # noqa: E402

CFG = r.CFG
SELECTION_CANONICAL_SHA256 = "ed737ace109ee3c78be97526eb1b259caed11342849fd3cbcb13c05458a00856"
# the historical task-adapter checkpoint directory / file names, assembled so this file does not contain them
HISTORICAL_TASK_ADAPTER_DIR = "objectnav_" + "v13" + "2_goal_prompt"
HISTORICAL_TASK_ADAPTER_FILE = "best_objectnav_" + "task_adapter"
PACKAGE_FILES = ("run_routes.py", "driver_entry.py", "worker_entry.py", "e7_support.py", "semantic_gt.py", "preflight.py",
                 "package_config.json", "README_ZH.md")


def package_files():
    names = list(PACKAGE_FILES) + [CFG["selection_file"]] + [f"pinned/scripts/{n}" for n in sorted(r.PINNED)] + ["pinned/PINNED.json"]
    return {str(P / n): e7.sha(P / n) for n in names}


class Checks(unittest.TestCase):
    def test_manifest(self):
        payload = e7.selection()
        eps = payload["episodes"]
        self.assertEqual(len(eps), r.N)
        self.assertEqual(len(eps), 36)
        self.assertEqual(len({e["identity_sha256"] for e in eps}), 36)
        self.assertEqual(len({e["scene_id"] for e in eps}), 36)
        self.assertEqual(payload["selection_sha256"], SELECTION_CANONICAL_SHA256)
        self.assertEqual(e7.canonical_selection_sha256(payload), SELECTION_CANONICAL_SHA256)
        self.assertEqual(CFG["selection_canonical_sha256"], SELECTION_CANONICAL_SHA256)
        self.assertEqual(e7.sha(P / CFG["selection_file"]), CFG["selection_file_sha256"])
        scenes = [e["scene_id"] for e in eps]
        self.assertEqual(scenes, sorted(scenes, key=lambda s: hashlib.sha256(("20260915:" + s).encode()).hexdigest()))
        self.assertTrue(all(e.get("content_path", "").endswith(f"/val/content/{e['scene_id']}.json.gz") for e in eps))

    def test_snapshot_matches_pins_and_no_drift(self):
        pinned = json.loads((P / "pinned/PINNED.json").read_text())
        for name, key in r.PINNED.items():
            self.assertEqual(e7.sha(P / "pinned/scripts" / name), CFG["code_sha256"][key], name)
            self.assertEqual(pinned["files"][name]["sha256"], CFG["code_sha256"][key], name)
        drift = r.code_drift()
        self.assertEqual(drift["snapshot"], [])
        self.assertFalse(drift["launch_refused"], drift)  # at preflight time the live staging code must still equal the pins
        self.assertTrue(r.LAUNCH_CRITICAL and all(k.startswith("nav3r/integration/") for k in r.LAUNCH_CRITICAL))

    def test_config_env_and_launcher(self):
        for kind in ("formal", "smoke"):
            for g in r.ALLOWED_GPUS:
                out, e, s = r.config(g, "test", kind=kind)
                self.assertEqual(e["OBJECTNAV_V26_TASK_ADAPTER"], "")
                self.assertEqual(e["OBJECTNAV_V26_ADAPTER_REPORT"], "")
                self.assertEqual(e["OBJECTNAV_V183_ACTIVE_CLASS_SAFE"], "0")
                self.assertEqual(e["OBJECTNAV_V182B_BARE_ADAPTER"], "0")
                self.assertEqual(e["OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY"], "0")
                self.assertEqual(e["OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152"], "0")
                self.assertEqual(e["OBJECTNAV_V26_POINT_CONTROL"], "none")
                self.assertEqual(e["OBJECTNAV_V26_EVAL_SPLIT"], "val")
                self.assertEqual(e["OBJECTNAV_V26_MAX_STEPS"], "500" if kind == "formal" else "64")
                self.assertEqual(e["OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE"], "defer_commit_until_translation")
                self.assertEqual(e["OBJECTNAV_V26_CUDA_VISIBLE_DEVICES"], str(g))
                self.assertEqual(e["NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION"], "0")
                self.assertEqual(e["NAV3R_E7_BARE_ROUTE"], "1")
                self.assertEqual(e["NAV3R_LONG_HISTORY_RUN_KIND"], kind)
                self.assertEqual(e["NAV3R_E7_CAPTURE_ROOT"], str(out))
                self.assertEqual(e["NAV3R_UNDERSTANDING_OUTPUT"], str(out))
                self.assertEqual(e["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(Path(e["NAV3R_E7_DRIVER"]).name, "driver_entry.py")
                self.assertEqual(Path(e["NAV3R_E7_WORKER"]).name, "worker_entry.py")
                self.assertNotIn("v132", json.dumps(e).lower())
                self.assertEqual(s.count('--worker-script "$NAV3R_E7_WORKER"'), 1)
                self.assertEqual(s.count('exec "$driver" "$NAV3R_E7_DRIVER" \\'), 1)
                self.assertEqual(s.count('--capture-training-root "$NAV3R_E7_CAPTURE_ROOT"'), 1)
                self.assertNotIn("mtu3d_objectnav_worker.py", s.split("exec ")[-1])
                self.assertEqual(subprocess.run(["bash", "-n"], input=s, text=True, capture_output=True).returncode, 0)
                self.assertTrue(str(out).startswith(str(P / ("runs" if kind == "formal" else "smoke_runs"))))

    def test_disallowed_gpus(self):
        for g in range(8):
            if g in r.ALLOWED_GPUS:
                continue
            with self.assertRaises(AssertionError):
                r.config(g, "test")
        self.assertTrue(set(r.ALLOWED_GPUS) <= {4, 5, 6, 7})

    def test_chunks(self):
        flat = [j for c in r.chunks() for j in c]
        self.assertEqual(flat, list(range(r.N)))  # manifest order, no reshuffle
        self.assertEqual(r.chunks(), r.chunks())
        self.assertTrue(all(0 < len(c) <= r.CHUNK for c in r.chunks()))
        self.assertEqual(r.chunks()[0][0], 0)

    def test_eligible(self):
        cards = [dict(gpu=0, used=1000, free=80000, util=0), dict(gpu=4, used=20000, free=60000, util=10), dict(gpu=5, used=20000, free=60000, util=0),
                 dict(gpu=6, used=79000, free=2000, util=0), dict(gpu=7, used=50000, free=30720, util=50)]
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [])], [5, 4, 7])
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [5, 5])], [4, 7])  # cap 2 per GPU
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [4])], [5, 7, 4])  # least loaded first
        self.assertEqual(r.eligible(cards, [4, 4, 5, 5, 7, 7]), [])
        cards[4]["free"] = 30719
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [])], [5, 4])
        cards[4]["free"] = 30720
        # an own job still warming up (no first audit row) blocks its card entirely
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [5], own_warming={5: 1})], [4, 7])
        # a launch on the card within the spacing interval blocks it; after the interval it is free again
        now = 1000.0
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [], last_launch={5: now - 10}, now=now, spacing_s=180)], [4, 7])
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [], last_launch={5: now - 181}, now=now, spacing_s=180)], [5, 4, 7])
        # a foreign job that started recently on the card reserves per-job memory
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [], foreign_warming={7: 1}, reserve_mib=1)], [5, 4])
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [], foreign_warming={4: 1}, reserve_mib=29280)], [5, 4, 7])
        self.assertEqual([x["gpu"] for x in r.eligible(cards, [], foreign_warming={4: 1}, reserve_mib=29281)], [5, 7])
        self.assertEqual(r.MIN_FREE_MIB, CFG["min_free_mib"])
        self.assertEqual(r.MAX_PER_GPU, CFG["jobs_per_gpu"])
        self.assertEqual(r.SMOKE_MAX_USED_MIB, 60000)
        self.assertGreaterEqual(r.PER_JOB_MIB, 12288)
        self.assertGreaterEqual(r.LAUNCH_SPACING_S, 120)
        self.assertGreaterEqual(r.reserve_mib(), r.PER_JOB_MIB)

    def test_gpu_observation_logic(self):
        pairs = [(1, 0), (10, 1), (11, 10), (12, 10), (20, 1), (21, 20)]
        self.assertEqual(r.descendants(10, pairs), {10, 11, 12})
        self.assertEqual(r.descendants(99, pairs), {99})
        apps = [("U4", "11", "5000"), ("U4", "12", "6000"), ("U4", "21", "7000"), ("U5", "11", "1")]
        self.assertEqual(r.job_memory(apps, "U4", {10, 11, 12}), 11000)
        self.assertEqual(r.job_memory(apps, "U5", {10, 11, 12}), 1)
        with tempfile.TemporaryDirectory(prefix="e7_ext_") as tmp:
            now = 5000.0
            status = Path(tmp) / "scheduler_status.json"
            status.write_text(json.dumps(dict(status="running", jobs=[
                dict(gpu=5, started=now - 30), dict(gpu=5, started=now - 30, finished=now - 1, exit_code=0),
                dict(gpu=6, started=now - 500), dict(gpu=7, started=now - 100), dict(gpu=7, started=now - 10)])))
            self.assertEqual(r.foreign_warming_jobs([status], now=now, spacing_s=180), {5: 1, 7: 2})
            status.write_text(json.dumps(dict(status="complete", jobs=[dict(gpu=5, started=now - 30)])))
            self.assertEqual(r.foreign_warming_jobs([status], now=now, spacing_s=180), {})
            self.assertEqual(r.foreign_warming_jobs([Path(tmp) / "missing.json"], now=now), {})

    def test_pending_partial_chunk_rerun_and_duplicates(self):
        eps = e7.selection()["episodes"]
        with tempfile.TemporaryDirectory(prefix="e7_runs_") as tmp:
            runs = Path(tmp)

            def attempt(tag, indices, complete_indices):
                d = runs / tag / "rollout"
                d.mkdir(parents=True)
                (runs / tag / "launch.json").write_text(json.dumps(dict(indices=indices)))
                (d / "records_mtu3d_baseline_1.jsonl").write_text("".join(
                    json.dumps(dict(status="complete", identity_sha256=eps[i]["identity_sha256"], steps=7)) + "\n" for i in complete_indices))

            self.assertEqual(r.pending_items(runs), r.chunks())
            attempt("e7bare_chunk00_g4_a1", [0, 1, 2, 3], [0, 1, 2])  # chunk 0 failed on its 4th identity
            pending = r.pending_items(runs)
            self.assertEqual(pending[0], [3])  # only the incomplete identity is re-issued, manifest order kept
            self.assertEqual(pending[1:], r.chunks()[1:])
            self.assertEqual(r.exhausted(runs), [])
            attempt("e7bare_chunk00_g5_a2", [3], [])  # second attempt failed too -> attempts exhausted
            self.assertEqual(r.pending_items(runs)[0], r.chunks()[1])
            self.assertEqual([x["index"] for x in r.exhausted(runs)], [3])
            self.assertEqual(r.attempts(runs), {0: 1, 1: 1, 2: 1, 3: 2})
            # a manual duplicate of identity 1: first run directory wins, no exception, reported
            before = len(r.DUPLICATE_RECORDS)
            attempt("e7bare_chunk00_g6_manual", [1], [1])
            done = r.complete(runs)
            self.assertEqual(len(done), 3)
            self.assertIn("e7bare_chunk00_g4_a1", done[eps[1]["identity_sha256"]]["_record_file"])
            self.assertEqual(len(r.DUPLICATE_RECORDS), before + 1)
            self.assertEqual(r.DUPLICATE_RECORDS[-1]["identity"], eps[1]["identity_sha256"])

    def test_e1_comparison_logic(self):
        rec = dict(steps=40, stop_called=True, decision_count=3, final_dtg_m=0.2, action_trace=[1, 2, 3], zplusm_runtime_used=True)
        self.assertEqual(r.compare_with_e1(rec, None), dict(available=False))
        same = r.compare_with_e1(rec, dict(rec, zplusm_runtime_used=False, policy="mtu3d_baseline"))
        self.assertTrue(same["available"] and same["steps_equal"] and same["action_trace_equal"] and same["stop_called_equal"])
        diff = r.compare_with_e1(rec, dict(rec, steps=41, action_trace=[1, 2], final_dtg_m=0.5))
        self.assertFalse(diff["steps_equal"] or diff["action_trace_equal"])
        self.assertAlmostEqual(diff["final_dtg_abs_delta_m"], 0.3)
        self.assertTrue(r.e1_agreement({})["informational_only"])

    def test_slots_v2_semantics(self):
        e7.import_v2()
        from long_history_support import SLOTS, slot_for, stage_for, select_rows
        self.assertEqual([list(s) for s in SLOTS], CFG["slots"])
        self.assertIsNone(slot_for(11))
        self.assertEqual(slot_for(12), 0)
        self.assertEqual(slot_for(49), 0)
        self.assertEqual(slot_for(50), 1)
        self.assertEqual(slot_for(199), 3)
        self.assertEqual(slot_for(200), 4)
        self.assertEqual(slot_for(499), 9)
        self.assertIsNone(slot_for(500))
        self.assertEqual([stage_for(x) for x in [12, 99, 100, 199, 200, 499]], ["early", "early", "middle", "middle", "late", "late"])
        rows = [{"pair": {"episode_identity_sha256": "a"}, "long_history": {"slot": slot_for(x), "action_count": x}} for x in [12, 30, 52, 105, 240, 260]]
        self.assertEqual([x["long_history"]["action_count"] for x in select_rows(rows)], [12, 52, 105, 240, 260])
        # multiple identities: first natural decision per (identity, slot); rows without slot ignored
        rows = [{"pair": {"episode_identity_sha256": i}, "long_history": {"slot": slot_for(x), "action_count": x}}
                for i, x in [("a", 12), ("b", 12), ("a", 20), ("b", 60), ("b", 61), ("a", 500)]]
        self.assertEqual([(x["pair"]["episode_identity_sha256"], x["long_history"]["action_count"]) for x in select_rows(rows)],
                         [("a", 12), ("b", 12), ("b", 60)])

    def test_wrappers_parse_and_anchor(self):
        env = dict(os.environ, NAV3R_E7_BARE_ROUTE="1", NAV3R_LONG_HISTORY_RUN_KIND="formal")
        for name in ("driver_entry.py", "worker_entry.py"):
            src = (P / name).read_text(encoding="utf-8")
            self.assertIn('source = P / "pinned/scripts/', src)  # executes the package snapshot, never the live staging file
            lines = [l for l in src.splitlines() if l.startswith('exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)')]
            self.assertEqual(len(lines), 1)
            anchor = lines[0]
            if name == "worker_entry.py":
                self.assertIn("e7_support=e7_support", anchor)  # injected code calls e7_support inside the exec'd worker
            old_env, old_argv = dict(os.environ), list(sys.argv)
            try:
                os.environ.update(env)
                sys.argv = [name, "--max-steps", "500"]
                g = {"__file__": str(P / name), "__name__": "wrapper_test", "ast": ast}
                exec(compile(src.replace(anchor, "ast.parse(text); E7_TEXT = text"), f"<preflight-{name}>", "exec"), g)
                text = g["E7_TEXT"]
                self.assertIsInstance(text, str)
                self.assertIn("NAV3R_E7_BARE_ROUTE" if name == "driver_entry.py" else "e7_support.build_pair(", text)
                self.assertIn("--maximum-training-cache-decisions" if name == "driver_entry.py" else "args.maximum_training_cache_decisions == 0", text)
                if name == "worker_entry.py":
                    self.assertIn("raw_ground=e7_bare_ground, raw_decision=e7_bare_decision", text)
                    self.assertIn("ground_exact_raw_bare=bool(torch.equal(", text)  # audit booleans are comparison outcomes
                    self.assertLess(text.index("e7_support.write_audit("), text.index('assert e7_checks["capture_attempted"]'))
                self.assertNotIn(HISTORICAL_TASK_ADAPTER_DIR, text)
            finally:
                os.environ.clear()
                os.environ.update(old_env)
                sys.argv = old_argv

    def test_no_training_no_task_adapter_checkpoint(self):
        for name in ("driver_entry.py", "worker_entry.py", "run_routes.py", "e7_support.py", "semantic_gt.py", "preflight.py", "package_config.json"):
            src = (P / name).read_text(encoding="utf-8")
            self.assertNotIn(".back" + "ward(", src)
            self.assertNotIn("optim" + "izer", src)
            self.assertNotIn(HISTORICAL_TASK_ADAPTER_DIR, src)
            self.assertNotIn(HISTORICAL_TASK_ADAPTER_FILE, src)

    def test_validate_run_synthetic(self):
        eps = e7.selection()["episodes"]
        with tempfile.TemporaryDirectory(prefix="e7_validate_") as tmp:
            run = Path(tmp) / "run"
            (run / "rollout").mkdir(parents=True)
            (run / "decision_caches").mkdir()
            k = eps[0]["identity_sha256"]
            cache = run / "decision_caches" / f"{k}_0000.pt"
            cache.write_bytes(b"x")
            rec = dict(status="complete", identity_sha256=k, policy="mtu3d_baseline", shared_task_adapter=None, point_adapter_kind=None,
                       shared_task_adapter_checkpoint_sha256=None, point_adapter_checkpoint_sha256=None, maximum_episode_steps=64,
                       initial_scan_steps=12, stop_called=True, steps=40, official_goal_coordinates_passed_to_policy=False,
                       simulator_semantic_sensor_enabled=False, zplusm_navigation_update_schedule="defer_commit_until_translation",
                       zplusm_runtime_used=True, point_fusion_evidence_mode="none", decision_count=1)
            records = run / "rollout/records_mtu3d_baseline_1.jsonl"
            records.write_text(json.dumps(rec) + "\n")
            audit = {key: True for key in r.AUDIT_INVARIANTS}
            audit.update(identity_sha256=k, decision_index=0, arbitration_enabled=False, fusion_active=False, cache_path=str(cache))
            (run / "actual_execution_audit.jsonl").write_text(json.dumps(audit) + "\n")
            row = dict(pair=dict(episode_identity_sha256=k, executed_equals_raw_bare_logits=True, same_state=True, teacher_used_by_model=False, point_cache_available=True),
                       long_history=dict(initial_scan_actions=12, action_count=12, additional_actions=0, uses_future_observations=False))
            (run / "rollout/paired_evaluation.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(r.validate_run(run, [0], kind="smoke")["records"], 1)
            (run / "rollout/teacher_labels.jsonl").write_text("{}\n")
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0], kind="smoke")
            (run / "rollout/teacher_labels.jsonl").unlink()
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0], kind="formal")  # budget mismatch (64 != 500)
            records.write_text(json.dumps(dict(rec, maximum_episode_steps=500)) + "\n")
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0], kind="formal")  # semantic GT missing
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0, 1], kind="smoke")  # second identity missing
            records.write_text(json.dumps(dict(rec, shared_task_adapter="x")) + "\n")
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0], kind="smoke")  # any task-adapter identity is rejected
            records.write_text(json.dumps(rec) + "\n")
            audit["ground_exact_raw_bare"] = False  # a recorded comparison failure is rejected
            (run / "actual_execution_audit.jsonl").write_text(json.dumps(audit) + "\n")
            with self.assertRaises(AssertionError):
                r.validate_run(run, [0], kind="smoke")

    def test_evaluator_self_test(self):
        evaluator = P / "pinned/scripts/evaluate_e7_replay.py"
        self.assertTrue(evaluator.is_file())
        self.assertEqual(e7.sha(evaluator), CFG["code_sha256"]["scripts/evaluate_e7_replay.py"])
        proc = subprocess.run([sys.executable, str(evaluator), "--self-test"], text=True, capture_output=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn('"self_test": "passed"', proc.stdout)
        self.assertIn('"training_report"', proc.stdout)  # E4 namespace attribute scan ran against the pinned E4
        self.assertIn("preregistration_amendment_readouts.json", proc.stdout)


def run_tests():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    return result


def freeze():
    R, S, V2 = r.R, r.C, r.V2
    assert not (P / "preregistration.json").exists() and not (P / "cpu_preflight.json").exists()
    for sub in ("runs", "smoke_runs", "controller_logs"):
        assert (P / sub).is_dir() and not any((P / sub).iterdir()), f"{sub}/ must be empty before the preregistration is frozen"
    for name in ("scheduler.lock", "scheduler_status.json", "STOP_REQUEST"):
        assert not (P / name).exists(), name
    tests = run_tests()
    assert tests.wasSuccessful()
    drift = r.code_drift()
    assert not drift["snapshot"] and not drift["launch_refused"], drift
    code = {}
    for rel in CFG["code_sha256"]:
        code[str(S / rel)] = e7.sha(S / rel)
        assert code[str(S / rel)] == CFG["code_sha256"][rel], rel
    for rel in CFG["v2_module_sha256"]:
        code[str(V2 / rel)] = e7.sha(V2 / rel)
        assert code[str(V2 / rel)] == CFG["v2_module_sha256"][rel], rel
    package = package_files()
    weights = {str(R / rel): e7.sha(R / rel) for rel in CFG["weights"]}
    prereg = dict(
        schema="nav3r-bare-frame-E7-understanding36-prereg/v2", created=time.time(), created_before_any_route=True,
        created_before_any_route_verified="runs/, smoke_runs/, controller_logs/ empty; no scheduler lock/status; live code equal to pins",
        program="bare_frame_program_20260918", experiment_id="E7", package=str(P),
        purpose=("Symmetric embodied-understanding evaluation of the bare_frame program on 36 HM3D ObjectNav-v2 val scenes: "
                 "the BARE frozen MTU3D drives its own 500-action route (12-turn target-free scan, natural STOP) while every natural "
                 "decision's same-state inputs are cached (batch + shadow ZPlusM/PTv3 candidate-local memory + raw bare logits + "
                 "reconstruction quality, v26 payload) so that any reader (bare, v182b point raw, v182b point deployed with v183) is "
                 "read out on identical states and candidate sets by replay, scored against official semantic-instance GT computed after the routes."),
        routes=dict(bare_self_driven=dict(this_package=True, policy="mtu3d_baseline", task_adapter=None, point_adapter=None, v183=False,
                                          point_runtime="shadow only (capture); executed Ground/og3d/Decision asserted bitwise equal to the raw bare stage-2 logits at every decision"),
                    nav3r_new_self_driven=dict(this_package=False, note="separate package after the v182b adapter is selected; same manifest, same slots, same GT step")),
        baseline_definition="bare frozen MTU3D; v132 appears nowhere (no arm, no training frame, no residual)",
        method_unchanged="v182 candidate-local reader between MTU3D layers 3/4 + quality gate, v183 arbitration rule unchanged; retrained in the bare frame (v182b)",
        code_sha256=code, package_sha256=package, weight_sha256=weights,
        code_pinning=dict(executed_snapshot="pinned/scripts/{mtu3d_objectnav_worker.py, run_mtu3d_objectnav_ab.py, run_objectnav_v26_eval_h100.sh} (byte copies taken at package generation; the wrappers exec / the launcher pipes these)",
                          replay_snapshot="pinned/scripts/{evaluate_e7_replay.py, evaluate_v182b_offline_gate.py, train_online_candidate_local_ptv3_mtu3d_v26.py}",
                          live_imports="nav3r/integration/* of the staging code root (SHA-checked before every launch and replay; drift refuses, never silently runs)",
                          staging_drift_policy="drift of snapshotted staging files is informational (plan/status print it); drift of live-imported files or of the snapshot refuses"),
        manifest=dict(file=str(P / CFG["selection_file"]), file_sha256=CFG["selection_file_sha256"], canonical_sha256=CFG["selection_canonical_sha256"],
                      source=CFG["selection_source"], scene_order="sha256(20260915:scene_id)", episode_order="sha256(20260915:canonical_identity)",
                      uses_outcomes=False, episodes=36, scenes=36, one_matched_episode_per_scene=True),
        budget=dict(formal_actions=500, initial_scan_actions=12, smoke_actions=64, natural_stop_retained=True, no_terminal_extra_forward=True),
        sampling=dict(rule="first natural high-level decision per fixed action slot; missing slots are not filled; all natural decisions cached for audit",
                      slots=CFG["slots"], stages=dict(early="[12,100)", middle="[100,200)", late="[200,500)")),
        capture=dict(payload_schema=e7.V26_CACHE_SCHEMA, rollout_policy=e7.BARE_POLICY, captured_before_policy_decision=True, goal_coordinates_in_artifact=False,
                     no_point_cache_states="light payload (batch + raw bare logits, schema %s); every reader reduces to the bare forward there" % e7.NOPOINT_SCHEMA,
                     geodesic_teacher_computed=False, observation_frames_and_support_points="v2 policy-side export (GT-free)",
                     same_state_row_schema=e7.PAIR_SCHEMA, audit_row_schema=e7.AUDIT_SCHEMA,
                     executed_vs_raw_comparison="per decision, torch.equal of the executed Ground/og3d/Decision against clones taken right after the frozen stage-2 forward; the audit row records the outcomes and is written before the assertions"),
        labels=dict(source="official HM3D semantic-instance GT, replayed by the pinned v2 labeler after the routes; never available to the policy",
                    positive_candidate=">= 50 matched support points AND one official target-category instance > 50 % of them (1 mm ray/depth consistency)",
                    target_observed="any earlier model input frame shows >= 231 pixels of a target instance",
                    sensor_alignment="re-rendered depth within 1 mm on >= 99.9 % of pixels for every frame"),
        readouts=dict(bare="executed raw bare Ground logits (cross-checked bitwise against the cache on CPU for every evaluated state, and against a fresh adapter-free forward during point replay)",
                      point_raw="v182b bare-frame reader, gate_mode raw", point_public="v182b bare-frame reader, gate_mode public (no v183)",
                      point_deployed="point_public + v183 active-class-safe arbitration (deployed Nav3R-new readout)",
                      checkpoints="v182b bare-frame source+gate selected by the E4 rule (median seed by net rescue)",
                      amendment_file="preregistration_amendment_readouts.json (schema nav3r-bare-frame-E7-readout-amendment/v1) listing the gate (and source) sha256; "
                                     "the evaluator REFUSES point readouts unless it exists, predates the evaluation and matches the supplied checkpoints; it is copied into results.json",
                      pipeline_smoke="--pipeline-smoke-only (with --allow-partial, output path containing 'smoke') exercises the point path without the amendment; "
                                     "its numbers are stamped meaningless and carry no decision rule; never an E7 result",
                      v132_frame_checkpoints="refused by the evaluator (no override)",
                      ptv3_zero_control="bitwise equal to the bare baseline on every replayed state (asserted)"),
        endpoints=dict(
            primary=dict(name="same-state OSG-Acc paired difference (point_deployed - bare)", population="observed-target states (missing positive candidates count as failures)",
                         period="all-period", estimator="scene macro average, paired common scenes", non_inferiority="95 % scene-bootstrap CI lower bound >= -2 pp",
                         gain_claim="95 % CI excludes 0 (lower bound > 0)"),
            exploratory=dict(metrics=["positive_set_nll", "mrr", "average_precision"], population="observed-target states with >= 1 positive candidate",
                             multiplicity="Bonferroni over 3 (CIs at 1 - 0.05/3)"),
            descriptive=["coverage (natural decisions, sampled states, observed, positive, point-cache states)", "unconditional OSG over all sampled states (unobserved = 0)",
                         "early/middle/late panels", "rescue/harm counts", "point_raw and point_public panels", "navigation StopSR025 (descriptive only)",
                         "E1-vs-E7 same-identity route agreement (informational)"]),
        bootstrap=dict(cluster="scene", paired=True, replicates=10000, seed=20260915),
        execution=dict(allowed_gpus=list(r.ALLOWED_GPUS), jobs_per_gpu=r.MAX_PER_GPU, min_free_mib=r.MIN_FREE_MIB, chunk_size=r.CHUNK,
                       per_job_mib=r.PER_JOB_MIB, per_job_reserve_rule="max(per_job_mib, peak measured by a validated smoke in smoke_runs/*/completion.json)",
                       launch_spacing_s=r.LAUNCH_SPACING_S, gpu_sample_interval_s=r.GPU_SAMPLE_INTERVAL_S,
                       placement="resource-only (nvidia-smi), outcome-independent; a card takes a new job only when no own job on it is still warming up (no first audit row), "
                                 "no own launch on it within launch_spacing_s, and free memory minus the reservation of foreign jobs started within launch_spacing_s "
                                 "(external_scheduler_status) >= min_free_mib; one job alone until the first per-decision audit row",
                       external_scheduler_status=[str(x) for x in r.EXTERNAL_STATUS], e1_package=str(r.E1_PACKAGE),
                       order="manifest order (preregistered sha256 scene order), fixed chunks", stop_file="STOP_REQUEST (no new dispatch; in-flight jobs finish)",
                       retries=dict(rule="only identities without a complete record are dispatched (a chunk is re-issued minus its complete identities); "
                                         "at most %d attempts per identity; re-attempts are technical only (crash, resource, shadow-side exception), never outcome-driven; "
                                         "a complete episode is never re-navigated" % r.MAX_ATTEMPTS,
                                    shadow_side_technical_failure="an exception raised by the shadow ZPlusM/PTv3 runtime aborts the episode deterministically; the identity is "
                                                                  "re-attempted once (technical), then recorded as missing with its reason (completion.json / status exhausted); "
                                                                  "missing identities are reported in the evaluation coverage and the paired-scene analysis uses the complete ones",
                                    duplicates="a manual duplicate complete record is resolved by the first run directory in sorted order and reported"),
                       semantic_gt="per job after navigation, same GPU, habitat39 env", smoke=dict(actions=64, route="manifest index 0", gpu_rule="< %d MiB used at launch" % r.SMOKE_MAX_USED_MIB,
                                                                                                   excluded_from_all_endpoints=True, measures_peak_job_memory=True),
                       bytecode="PYTHONDONTWRITEBYTECODE=1 / sys.dont_write_bytecode for every process that imports the pre-existing v2 modules"),
        audit="every decision: task adapter absent; executed Ground/og3d/Decision bitwise equal to raw bare logits; point runtime shadow only; frozen versions unchanged; no gradient graph; per-decision audit row with comparison outcomes",
        process_deviations_recorded=["two 64-action GPU smokes were run on GPU 4 before this package (r1 17:27 failed at decision 0 on a wrapper NameError after its first cache; r2 17:29 passed); "
                                     "neither is used; this package's smoke is the third and measures the job's peak memory"],
        outcome_selection=False, old_directories_modified=False, v132_anywhere=False, no_training=True)
    for name, data in (("preregistration.json", prereg), ("cpu_preflight.json", dict(passed=True, tests=tests.testsRun, code_sha256=code, package_sha256=package, created=time.time()))):
        with (P / name).open("x") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    print(json.dumps(dict(passed=True, tests=tests.testsRun, selection_canonical_sha256=CFG["selection_canonical_sha256"], preregistration=str(P / "preregistration.json")), indent=2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--tests-only", action="store_true")
    args = a.parse_args()
    if args.tests_only:
        sys.exit(0 if run_tests().wasSuccessful() else 1)
    freeze()
