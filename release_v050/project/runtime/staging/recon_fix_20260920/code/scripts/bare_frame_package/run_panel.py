"""bare_frame E5 (66-panel) / E6 (paired-sequential 983) scheduler; resource-only placement on GPUs 5/6/7.

Derived from publication/physbench_objectnav_correct_no_task66_20260915_r1/run66.py and
publication/bare_e1_full983_20260918_r1/run983.py.  Everything experiment-specific comes from
package_config.json written by scripts/make_bare_frame_nav_package.py (arms, selection, chunking,
GPU whitelist, provenance paths, E6 identity order and looks).  The scheduler never reads outcomes:
placement depends only on nvidia-smi, the per-arm chain audit, STOP_REQUEST and (E6) the
preregistered look decisions written by analyze_e6.py.  The `bare` arm is never launched: it is
read from the E1 records.
"""
import argparse, hashlib, json, os, random, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text())
R = Path(CFG["runtime_root"]); C = Path(CFG["code_root"])
ALLOWED_GPUS = tuple(CFG["allowed_gpus"])
# max_point_jobs_per_gpu: one int for every allowed GPU (E5/E6) or {gpu: cap} (E5X: GPU 4 cap 1, others 2).
_cap = CFG["max_point_jobs_per_gpu"]
PER_GPU_CAP = {g: int(_cap[str(g)] if isinstance(_cap, dict) else _cap) for g in ALLOWED_GPUS}
MAX_PER_GPU = max(PER_GPU_CAP.values())
MIN_FREE_MIB = int(CFG["min_free_mib"]); CHUNK = int(CFG["chunk_size"]); N = int(CFG["episode_count"])
ARMS = CFG["arms"]; RUN_ARMS = [a for a in CFG["arm_order"] if ARMS[a]["runs"]]
EXPERIMENT = CFG["experiment"]; PROV = CFG["provenance"]
PIPELINE_SMOKE = bool(CFG.get("pipeline_smoke_only"))
EXPLORATORY = bool(CFG.get("exploratory"))  # E5X: NOT confirmatory; launcher gets OBJECTNAV_V182B_EXPLORATORY=1
AUDIT_INVARIANTS = ["task_adapter_absent", "baseline_ground_exact_native", "baseline_decision_exact_native",
                    "final_ground_exact_expected_branch", "frozen_versions_unchanged", "no_gradient_graph"]


class AuditFailure(AssertionError):
    """A wrapper audit row violated an invariant; the scheduler drains in-flight jobs and stops."""


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + ".tmp"); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def episodes():
    return json.loads((P / CFG["selection_file"]).read_text())["episodes"]


def identity_order(eps=None, seed=None):
    """E6: scene-balanced round-robin order of episode indices with a fixed seed (every prefix is
    scene-balanced until small scenes are exhausted).  E5: identity order of the selection."""
    eps = episodes() if eps is None else eps
    if EXPERIMENT != "e6" and seed is None:
        return list(range(len(eps)))
    seed = CFG["order_seed"] if seed is None else seed
    by_scene = defaultdict(list)
    for i, e in enumerate(eps): by_scene[e["scene_id"]].append(i)
    rng = random.Random(seed); scenes = sorted(by_scene); rng.shuffle(scenes)
    for s in scenes: rng.shuffle(by_scene[s])
    out = []
    while any(by_scene.values()):
        for s in scenes:
            if by_scene[s]: out.append(by_scene[s].pop())
    return out


def chunks():
    order = identity_order(); return [order[i:i + CHUNK] for i in range(0, len(order), CHUNK)]


def jobs():
    """Preregistered dispatch list [(arm, chunk_index, [episode indices])]; E5 interleaves arms per chunk."""
    return [(arm, ci, c) for ci, c in enumerate(chunks()) for arm in RUN_ARMS]


def look_boundaries():
    return list(CFG.get("looks", []))


def chunk_start_position(ci): return ci * CHUNK


def look_decisions():
    out = {}
    for k in range(1, len(look_boundaries()) + 1):
        f = P / "looks" / f"look{k}_decision.json"
        if f.exists(): out[k] = json.loads(f.read_text())
    return out


def dispatch_allowed(ci, decisions):
    """E6 look gate: a chunk starting at order position s may start only when every look whose
    boundary b <= s has a recorded decision 'continue'.  A 'stop' decision blocks everything after."""
    if EXPERIMENT != "e6": return True
    s = chunk_start_position(ci)
    for k, b in enumerate(look_boundaries(), start=1):
        if b <= s:
            d = decisions.get(k)
            if d is None or d.get("decision") != "continue": return False
    return True


def config(arm, gpu, tag):
    assert gpu in ALLOWED_GPUS and arm in RUN_ARMS
    spec = ARMS[arm]; out = P / "runs" / arm / tag
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OBJECTNAV_", "NAV3R_MATCHED_", "NAV3R_CPL_", "NAV3R_BARE_",
           "NAV3R_UNDERSTANDING_", "NAV3R_LONG_HISTORY_", "NAV3R_ACTIVE_SEMANTIC_", "NAV3R_NO_TASK_"))}
    env.update(OBJECTNAV_V26_CODE_ROOT=str(C), OBJECTNAV_V26_EVAL_SELECTION=str(P / CFG["selection_file"]), OBJECTNAV_V26_EVAL_SPLIT="val",
        OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec["point_control"], OBJECTNAV_V26_TASK_ADAPTER="",
        OBJECTNAV_V26_ADAPTER_REPORT=PROV["adapter_report"], OBJECTNAV_V182_AGGREGATE_REPORT=PROV["aggregate_report"],
        OBJECTNAV_V182B_BARE_ADAPTER="1",
        OBJECTNAV_V182B_EXPLORATORY="1" if EXPLORATORY else "0",
        OBJECTNAV_V183_ACTIVE_CLASS_SAFE="1" if spec["v183"] else "0",
        OBJECTNAV_V183_MECHANISM_REPORT=PROV["mechanism_report"] if spec["v183"] else "",
        OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="1" if spec["shared_audit"] else "0",
        OBJECTNAV_V26_MAX_STEPS="500", OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="defer_commit_until_translation",
        OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX="0",
        NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION="1",
        NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / "worker_entry.py"),
        NAV3R_BARE_AUDIT_PATH=str(out / "actual_execution_audit.jsonl"),
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
    text = (C / "scripts/run_objectnav_v26_eval_h100.sh").read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    return out, env, text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')


def read_records(root, pattern, expected=None, strict=True):
    rows = {}
    for f in sorted(Path(root).glob(pattern)):
        for l in f.open():
            if not l.endswith("\n") or not l.strip(): continue
            x = json.loads(l)
            if x.get("status") != "complete": continue
            k = x["identity_sha256"]
            if expected is not None and k not in expected: continue
            if k in rows:
                if strict: raise AssertionError((k, str(f)))
                continue
            rows[k] = x
    return rows


def complete(arm):
    expected = {e["identity_sha256"] for e in episodes()}
    if not ARMS[arm]["runs"]:
        src = ARMS[arm]["source"]; return read_records(src["records_root"], src["records_glob"], expected, strict=False)
    return read_records(P / "runs" / arm, "*/rollout/records_*.jsonl", expected, strict=True)


def shard(arm, gpu, tag, indices):
    assert not PIPELINE_SMOKE, "pipeline-smoke packages are never sharded by the scheduler"
    prereg = json.loads((P / "preregistration.json").read_text())
    for p, h in prereg["code_sha256"].items(): assert sha(p) == h, p
    for p, h in prereg["provenance_sha256"].items(): assert sha(p) == h, p
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < N for i in indices)
    out, env, text = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    command = ["bash", "-s", "--", "nav3r_zplusm_mtu3d", PROV["adapter_checkpoint"], str(gpu), ",".join(map(str, indices)), "rollout"]
    j = dict(arm=arm, gpu=gpu, indices=indices, started=time.time(), command=command, task_adapter=None, exploratory=EXPLORATORY,
             point_adapter=dict(path=PROV["adapter_checkpoint"], sha256=PROV["adapter_checkpoint_sha256"], reference_frame="bare_mtu3d"),
             v183=ARMS[arm]["v183"], point_control=ARMS[arm]["point_control"], environment={k: v for k, v in env.items() if k.startswith(("OBJECTNAV_", "NAV3R_"))})
    save(out / "launch.json", j)
    with (out / "navigation.log").open("x") as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j["pid"] = proc.pid; save(out / "launch.json", j); proc.communicate(text.encode())
    done = complete(arm)
    j.update(exit_code=proc.returncode, finished=time.time(), missing_indices=[i for i in indices if eps[i]["identity_sha256"] not in done])
    save(out / "completion.json", j)
    return int(proc.returncode != 0 or bool(j["missing_indices"]))


def audit_rows(arm):
    for f in (P / "runs" / arm).glob("*/actual_execution_audit.jsonl"):
        for l in f.open():
            if not l.endswith("\n"): continue
            yield json.loads(l)


def arm_audited(arm):
    """True once one real decision of this arm passed the wrapper's assertions with the point chain
    active (nonzero write observed unless the arm zeroes the write or the PTv3 evidence by design).
    Raises AuditFailure (never a bare AssertionError) on the first violated audit row."""
    spec = ARMS[arm]
    for x in audit_rows(arm):
        try:
            assert x["arm"] == arm and all(x[k] is True for k in AUDIT_INVARIANTS), x
            assert x["arbitration_enabled"] is spec["v183"] and x["point_control"] == spec["point_control"]
            if spec["v183"]: assert x["final_decision_exact_native"] is True
            if spec["expect_exact_bare"]: assert x["final_ground_exact_native"] is True and x["final_decision_exact_native"] is True
        except (AssertionError, KeyError) as error:
            raise AuditFailure(json.dumps(dict(arm=arm, identity=x.get("identity_sha256"), decision_index=x.get("decision_index"), error=str(error)[:500]))) from error
        if not x["fusion_active"]: continue
        if spec["write_disabled"] or spec["point_control"] == "ptv3_backbone_zero": return True
        if x["write_observation"]["nonzero_calls"] > 0: return True
    return False


def eligible(cards, active):
    return [c for c in sorted(cards, key=lambda c: (c["util"], -c["free"]))
            if c["gpu"] in ALLOWED_GPUS and c["free"] >= MIN_FREE_MIB and active.count(c["gpu"]) < PER_GPU_CAP[c["gpu"]]]


def pending_jobs():
    eps = episodes(); done = {arm: complete(arm) for arm in RUN_ARMS}
    return [(arm, ci, c) for arm, ci, c in jobs() if any(eps[i]["identity_sha256"] not in done[arm] for i in c)]


def schedule():
    assert not PIPELINE_SMOKE, "pipeline-smoke packages are never scheduled"
    pre = json.loads((P / "cpu_preflight.json").read_text()); assert pre["passed"]
    assert (P / "preregistration.json").exists(), "preflight.py must freeze preregistration.json before scheduling"
    with (P / "scheduler.lock").open("x") as f: f.write(str(os.getpid()))
    pending = pending_jobs()
    if (P / "STOP_REQUEST").exists(): pending = []
    state = dict(status="running", experiment=EXPERIMENT, role=CFG.get("role"), exploratory=EXPLORATORY, not_confirmatory_banner=CFG.get("not_confirmatory_banner"),
                 pid=os.getpid(), started=time.time(), jobs=[], pending=[(a, ci) for a, ci, _ in pending],
                 max_point_jobs_per_gpu={str(g): c for g, c in PER_GPU_CAP.items()}, min_free_mib=MIN_FREE_MIB, allowed_gpus=list(ALLOWED_GPUS), arms=RUN_ARMS)
    active = []; failed = False; audit_failure = None
    while pending or active:
        for item in list(active):
            proc, j, log = item; rc = proc.poll()
            if rc is None: continue
            log.close(); j.update(exit_code=rc, finished=time.time()); active.remove(item)
            if rc: failed = True
        audited = {}
        for arm in RUN_ARMS:
            try:
                audited[arm] = arm_audited(arm)
            except AuditFailure as error:
                # An invariant violation is a protocol failure, not a crash: stop dispatching, let
                # in-flight shards finish unsupervised-free (they keep their own assertions), record it.
                audited[arm] = False; audit_failure = audit_failure or str(error); pending = []
        state["chain_audit_passed"] = audited
        if audit_failure: state["audit_failure"] = audit_failure
        decisions = look_decisions(); state["look_decisions"] = {str(k): v.get("decision") for k, v in decisions.items()}
        if (P / "STOP_REQUEST").exists() and pending:
            state["stop_requested"] = time.time(); pending = []
        if audit_failure:
            state["status"] = "audit_failure_draining_inflight"
            if not active: break
        elif failed:
            state["status"] = "failure_draining_inflight"
            if not active: break
        elif pending:
            raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
            cards = [dict(zip(("gpu", "free", "util"), map(int, l.split(",")))) for l in raw.splitlines()]
            choices = eligible(cards, [j["gpu"] for _, j, _ in active])
            for card in choices:
                pick = None
                for t in pending:
                    if not dispatch_allowed(t[1], decisions): continue
                    if not audited[t[0]] and any(j["arm"] == t[0] for _, j, _ in active): continue  # one job per arm until its chain audit passes
                    pick = t; break
                if pick is None: break
                arm, ci, ix = pick; pending.remove(pick); gpu = card["gpu"]
                tag = f"{EXPERIMENT}_{arm}_chunk{ci:03d}_g{gpu}_r1"
                if (P / "runs" / arm / tag).exists(): tag += f"_{int(time.time())}"
                (P / "controller_logs").mkdir(exist_ok=True); log = (P / "controller_logs" / (tag + ".log")).open("x")
                proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "shard", "--arm", arm, "--gpu", str(gpu), "--tag", tag, "--indices", ",".join(map(str, ix))],
                                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                j = dict(tag=tag, arm=arm, gpu=gpu, chunk=ci, indices=ix, pid=proc.pid, started=time.time()); state["jobs"].append(j); active.append((proc, j, log))
            if not active and pending and not any(dispatch_allowed(t[1], decisions) for t in pending):
                state["status"] = "waiting_for_look_decision"
        state.update(updated=time.time(), pending=[(a, ci) for a, ci, _ in pending], completed_count={arm: len(complete(arm)) for arm in RUN_ARMS})
        save(P / "scheduler_status.json", state)
        if pending or active: time.sleep(30)
    done = {arm: len(complete(arm)) for arm in RUN_ARMS}
    all_done = all(v == N for v in done.values())
    if audit_failure: final = "needs_diagnosis_audit_failure"
    elif all_done and not failed: final = "complete"
    elif (P / "STOP_REQUEST").exists(): final = "stopped"
    else: final = "needs_diagnosis"
    state.update(status=final, completed_count=done, finished=time.time())
    save(P / "scheduler_status.json", state); (P / "scheduler.lock").unlink(missing_ok=True)
    return int(state["status"] != "complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("mode", choices=["schedule", "shard", "plan"]); p.add_argument("--arm"); p.add_argument("--gpu", type=int); p.add_argument("--tag"); p.add_argument("--indices")
    a = p.parse_args()
    if a.mode == "plan":
        print(json.dumps(dict(experiment=EXPERIMENT, role=CFG.get("role"), exploratory=EXPLORATORY, arms=RUN_ARMS, chunk=CHUNK, jobs=len(jobs()), looks=look_boundaries(),
                              allowed_gpus=list(ALLOWED_GPUS), max_point_jobs_per_gpu={str(g): c for g, c in PER_GPU_CAP.items()},
                              order_sha256=hashlib.sha256(json.dumps(identity_order()).encode()).hexdigest()), indent=2)); sys.exit(0)
    sys.exit(schedule() if a.mode == "schedule" else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(",")]))
