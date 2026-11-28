"""pcv nav-arm scheduler: Exp 0 oracle ceiling and Exp 3 rerank panels on GPUs 4-7.

Derived from publication/bare_e5x_panel66_20260919_r1/run_panel.py.  Everything experiment-specific
comes from package_config.json (arms, selection, chunking, GPU caps, provenance); the scheduler
never reads an outcome -- placement depends only on nvidia-smi, the per-arm audit and STOP_REQUEST.
The `bare` arm is never launched: it is read from the E1 records.

CONCURRENCY (the lead's standing policy: keep the GPUs busy, pack several small jobs per card).
  per-GPU caps {4: 3, 5: 5, 6: 5, 7: 5}, min free 14 GiB, 45 s minimum spacing between launches,
  nvidia-smi sampled every 30 s.  GPU 4 also hosts another user's resident 19.4 GB process, hence
  its lower cap; the min-free rule keeps >= 14 GiB headroom on every card at dispatch time.
  Oracle arms run --policy mtu3d_baseline (no ZPlusM / PTv3 / MVSplat), so they are markedly
  cheaper than the point-substrate arms and pack well.

MODES
  plan        print the preregistered dispatch list, the order hash and the GPU policy; runs nothing
  dryrun      plan + render every launch command and environment WITHOUT starting a process
  selftest    unit tests of the scheduler's pure functions (no GPU, no data)
  smoke       one episode of one arm on one GPU (the arm's end-to-end GPU check)
  shard       launch one chunk of one arm on one GPU (called by `schedule`)
  schedule    the panel
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text())
R = Path(CFG["runtime_root"])
C = Path(CFG["code_root"])
ALLOWED_GPUS = tuple(CFG["allowed_gpus"])
PER_GPU_CAP = {g: int(CFG["max_jobs_per_gpu"][str(g)]) for g in ALLOWED_GPUS}
MIN_FREE_MIB = int(CFG["min_free_mib"])
LAUNCH_SPACING_S = float(CFG["launch_spacing_seconds"])
SAMPLE_S = float(CFG["nvidia_smi_sample_seconds"])
CHUNK = int(CFG["chunk_size"])
N = int(CFG["episode_count"])
ARMS = CFG["arms"]
RUN_ARMS = [a for a in CFG["arm_order"] if ARMS[a]["runs"]]
EXPERIMENT = CFG["experiment"]
PROV = CFG["provenance"]
AUDIT_INVARIANTS = ["task_adapter_absent", "baseline_exact_native", "decision_exact_native",
                    "frontier_logits_unchanged", "frozen_versions_unchanged", "no_gradient_graph"]


class AuditFailure(AssertionError):
    """A wrapper audit row violated an invariant; drain in-flight jobs and stop dispatching."""


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(j, indent=2))
    os.replace(t, p)


def episodes():
    return json.loads((P / CFG["selection_file"]).read_text())["episodes"]


def identity_order(eps=None, seed=None):
    """Scene-balanced round-robin order with a fixed seed: every prefix stays scene-balanced until
    the small scenes run out, so a partial panel is never concentrated in a few scenes."""
    eps = episodes() if eps is None else eps
    seed = CFG["order_seed"] if seed is None else seed
    by_scene = defaultdict(list)
    for i, e in enumerate(eps):
        by_scene[e["scene_id"]].append(i)
    rng = random.Random(seed)
    scenes = sorted(by_scene)
    rng.shuffle(scenes)
    for s in scenes:
        rng.shuffle(by_scene[s])
    out = []
    while any(by_scene.values()):
        for s in scenes:
            if by_scene[s]:
                out.append(by_scene[s].pop())
    return out


def chunks():
    order = identity_order()
    return [order[i:i + CHUNK] for i in range(0, len(order), CHUNK)]


def jobs():
    return [(arm, ci, c) for ci, c in enumerate(chunks()) for arm in RUN_ARMS]


def config(arm, gpu, tag, *, indices=None, max_steps=None, split=None, selection=None,
           chain_smoke=False):
    """The launch environment and the (in-memory patched) launcher text for one shard."""
    assert gpu in ALLOWED_GPUS and arm in RUN_ARMS
    spec = ARMS[arm]
    out = P / "runs" / arm / tag
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("OBJECTNAV_", "NAV3R_MATCHED_", "NAV3R_CPL_", "NAV3R_BARE_",
                                "NAV3R_PCV_", "NAV3R_UNDERSTANDING_", "NAV3R_LONG_HISTORY_",
                                "NAV3R_ACTIVE_SEMANTIC_", "NAV3R_NO_TASK_"))}
    point = bool(spec["point_substrate"])
    env.update(
        OBJECTNAV_V26_CODE_ROOT=str(C),
        OBJECTNAV_V26_EVAL_SELECTION=str(P / (selection or CFG["selection_file"])),
        OBJECTNAV_V26_EVAL_SPLIT=str(split or CFG["split"]),
        OBJECTNAV_V26_EVAL_ROOT=str(out),
        OBJECTNAV_V26_POINT_CONTROL=spec["point_control"],
        OBJECTNAV_V26_TASK_ADAPTER="",
        OBJECTNAV_V26_ADAPTER_REPORT=(PROV["adapter_report"] if point else ""),
        OBJECTNAV_V182_AGGREGATE_REPORT=(PROV["aggregate_report"] if point else ""),
        OBJECTNAV_V182B_BARE_ADAPTER="1" if point else "0",
        OBJECTNAV_V182B_EXPLORATORY="1" if point else "0",
        OBJECTNAV_V183_ACTIVE_CLASS_SAFE="0",
        OBJECTNAV_V183_MECHANISM_REPORT="",
        OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="0",
        OBJECTNAV_V26_MAX_STEPS=str(max_steps or CFG["max_steps"]),
        OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="defer_commit_until_translation",
        OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu),
        OBJECTNAV_V26_HABITAT_GPU_INDEX="0",
        # only valid for the Nav3R point policy; the worker refuses it under mtu3d_baseline
        NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION=("1" if point else ""),
        NAV3R_PCV_ARM=arm,
        NAV3R_PCV_ARM_SPEC=json.dumps(spec, sort_keys=True),
        NAV3R_PCV_WORKER=str(P / "worker_entry.py"),
        NAV3R_PCV_RUNNER=str(P / "runner_entry.py"),
        NAV3R_PCV_AUDIT_PATH=str(out / "actual_execution_audit.jsonl"),
        NAV3R_PCV_PATCHED_SOURCE_PATH=str(out / "patched_worker_source.py"),
        NAV3R_PCV_PATCHED_RUNNER_PATH=str(out / "patched_runner_source.py"),
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
    if chain_smoke:
        # the launcher refuses a short episode unless the chain-smoke gate is set, and that gate
        # itself requires split=train, max_steps=20 and exactly one episode index
        assert env["OBJECTNAV_V26_EVAL_SPLIT"] == "train" and env["OBJECTNAV_V26_MAX_STEPS"] == "20"
        assert indices is not None and len(indices) == 1
        env["OBJECTNAV_V26_CHAIN_SMOKE"] = "1"
    if spec["oracle"]:
        # the cheating gate is explicit, per-arm, and never inherited from the caller's environment
        assert CFG["allow_oracle_cheating_arm"] is True
        env["NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM"] = "1"
    text = (C / "scripts/run_objectnav_v26_eval_h100.sh").read_text()
    for old, new in (('--worker-script "$code/scripts/mtu3d_objectnav_worker.py"',
                      '--worker-script "$NAV3R_PCV_WORKER"'),
                     ('exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\',
                      'exec "$driver" "$NAV3R_PCV_RUNNER" \\')):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return out, env, text


def launch_command(arm, gpu, indices):
    return ["bash", "-s", "--", ARMS[arm]["policy"], PROV["adapter_checkpoint"], str(gpu),
            ",".join(map(str, indices)), "rollout"]


def read_records(root, pattern, expected=None, strict=True):
    rows = {}
    for f in sorted(Path(root).glob(pattern)):
        for line in f.open():
            if not line.endswith("\n") or not line.strip():
                continue
            x = json.loads(line)
            if x.get("status") != "complete":
                continue
            k = x["identity_sha256"]
            if expected is not None and k not in expected:
                continue
            if k in rows:
                if strict:
                    raise AssertionError((k, str(f)))
                continue
            rows[k] = x
    return rows


def complete(arm):
    expected = {e["identity_sha256"] for e in episodes()}
    if not ARMS[arm]["runs"]:
        src = ARMS[arm]["source"]
        return read_records(src["records_root"], src["records_glob"], expected, strict=False)
    return read_records(P / "runs" / arm, "*/rollout/records_*.jsonl", expected, strict=True)


def audit_rows(arm):
    for f in (P / "runs" / arm).glob("*/actual_execution_audit.jsonl"):
        for line in f.open():
            if not line.endswith("\n"):
                continue
            yield json.loads(line)


def arm_audited(arm):
    """True once one real decision of this arm passed every wrapper assertion.  Raises AuditFailure
    (never a bare AssertionError) on the first violated row."""
    spec = ARMS[arm]
    seen = False
    for x in audit_rows(arm):
        try:
            assert x["arm"] == arm and all(x[k] is True for k in AUDIT_INVARIANTS), x
            assert x["oracle"] is bool(spec["oracle"])
            assert x["rerank"] is bool(spec["rerank"])
            assert x["point_substrate"] is bool(spec["point_substrate"])
            assert x["goal_coordinates_used"] is bool(spec["oracle"])
            assert x["teacher_labels_used"] is False and x["navigation_outcomes_used"] is False
            if spec["expect_exact_bare"]:
                assert x["ground_exact_native"] is True and x["ground_max_abs_delta"] == 0.0
            if spec["point_substrate"]:
                assert x["write_observation"]["disabled"] is True
                assert x["write_observation"]["max_applied"] == 0.0
            if not x["active_class_object"]:
                assert x["ground_exact_native"] is True
        except (AssertionError, KeyError) as error:
            raise AuditFailure(json.dumps(dict(
                arm=arm, identity=x.get("identity_sha256"), decision_index=x.get("decision_index"),
                error=str(error)[:500]))) from error
        seen = True
    return seen


def eligible(cards, active):
    return [c for c in sorted(cards, key=lambda c: (c["util"], -c["free"]))
            if c["gpu"] in ALLOWED_GPUS and c["free"] >= MIN_FREE_MIB
            and active.count(c["gpu"]) < PER_GPU_CAP[c["gpu"]]]


def pending_jobs():
    eps = episodes()
    done = {arm: complete(arm) for arm in RUN_ARMS}
    return [(arm, ci, c) for arm, ci, c in jobs()
            if any(eps[i]["identity_sha256"] not in done[arm] for i in c)]


def shard(arm, gpu, tag, indices, *, smoke=False, max_steps=None, split=None, selection=None):
    # The launcher refuses an episode shorter than 500 steps unless the chain-smoke gate is set,
    # and that gate itself only accepts max_steps=20.  A full-length (500-step) smoke therefore
    # runs WITHOUT the gate; it is the one that reaches decision indices where the object branch
    # can open and the arm rule can actually fire.
    chain_smoke = bool(smoke) and int(max_steps or CFG["max_steps"]) == 20
    prereg = P / "preregistration.json"
    if prereg.exists():
        pre = json.loads(prereg.read_text())
        for p, h in pre.get("code_sha256", {}).items():
            assert sha(p) == h, p
    eps = json.loads((P / (selection or CFG["selection_file"])).read_text())["episodes"]
    assert indices and len(indices) == len(set(indices)) and all(0 <= i < len(eps) for i in indices)
    out, env, text = config(arm, gpu, tag, indices=indices, max_steps=max_steps, split=split,
                            selection=selection, chain_smoke=chain_smoke)
    out.mkdir(parents=True, exist_ok=False)
    command = launch_command(arm, gpu, indices)
    j = dict(arm=arm, gpu=gpu, indices=indices, started=time.time(), command=command, smoke=bool(smoke),
             task_adapter=None, oracle=bool(ARMS[arm]["oracle"]), confirmatory=False, exploratory=True,
             cheating_upper_bound=bool(ARMS[arm]["oracle"]),
             point_substrate=bool(ARMS[arm]["point_substrate"]),
             rerank=bool(ARMS[arm]["rerank"]), rerank_lambda=ARMS[arm]["rerank_lambda"],
             scorer=ARMS[arm]["scorer"], max_steps=int(env["OBJECTNAV_V26_MAX_STEPS"]),
             split=env["OBJECTNAV_V26_EVAL_SPLIT"], chain_smoke=chain_smoke,
             environment={k: v for k, v in env.items() if k.startswith(("OBJECTNAV_", "NAV3R_"))})
    save(out / "launch.json", j)
    with (out / "navigation.log").open("x") as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log,
                                stderr=subprocess.STDOUT)
        j["pid"] = proc.pid
        save(out / "launch.json", j)
        proc.communicate(text.encode())
    done = read_records(out, "*/rollout/records_*.jsonl", strict=False) if smoke else complete(arm)
    j.update(exit_code=proc.returncode, finished=time.time(),
             missing_indices=[i for i in indices if eps[i]["identity_sha256"] not in done])
    save(out / "completion.json", j)
    return int(proc.returncode != 0 or bool(j["missing_indices"]))


def schedule():
    assert (P / "cpu_preflight.json").exists() and json.loads((P / "cpu_preflight.json").read_text())["passed"]
    with (P / "scheduler.lock").open("x") as f:
        f.write(str(os.getpid()))
    pending = pending_jobs()
    if (P / "STOP_REQUEST").exists():
        pending = []
    state = dict(status="running", experiment=EXPERIMENT, role=CFG.get("role"), confirmatory=False,
                 exploratory=True, cheating_upper_bound_arms=[a for a in RUN_ARMS if ARMS[a]["oracle"]],
                 banner=CFG["banner"], pid=os.getpid(), started=time.time(), jobs=[],
                 pending=[(a, ci) for a, ci, _ in pending],
                 max_jobs_per_gpu={str(g): c for g, c in PER_GPU_CAP.items()},
                 min_free_mib=MIN_FREE_MIB, launch_spacing_seconds=LAUNCH_SPACING_S,
                 nvidia_smi_sample_seconds=SAMPLE_S, allowed_gpus=list(ALLOWED_GPUS), arms=RUN_ARMS)
    active, failed, audit_failure, last_launch = [], False, None, 0.0
    while pending or active:
        for item in list(active):
            proc, j, log = item
            rc = proc.poll()
            if rc is None:
                continue
            log.close()
            j.update(exit_code=rc, finished=time.time())
            active.remove(item)
            if rc:
                failed = True
        audited = {}
        for arm in RUN_ARMS:
            try:
                audited[arm] = arm_audited(arm)
            except AuditFailure as error:
                audited[arm] = False
                audit_failure = audit_failure or str(error)
                pending = []
        state["chain_audit_passed"] = audited
        if audit_failure:
            state["audit_failure"] = audit_failure
        if (P / "STOP_REQUEST").exists() and pending:
            state["stop_requested"] = time.time()
            pending = []
        if audit_failure:
            state["status"] = "audit_failure_draining_inflight"
            if not active:
                break
        elif failed:
            state["status"] = "failure_draining_inflight"
            if not active:
                break
        elif pending and (time.time() - last_launch) >= LAUNCH_SPACING_S:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                 "--format=csv,noheader,nounits"], text=True)
            cards = [dict(zip(("gpu", "free", "util"), map(int, l.split(",")))) for l in raw.splitlines()]
            for card in eligible(cards, [j["gpu"] for _, j, _ in active]):
                pick = None
                for t in pending:
                    # one job per arm until that arm's per-decision audit has passed once
                    if not audited[t[0]] and any(j["arm"] == t[0] for _, j, _ in active):
                        continue
                    pick = t
                    break
                if pick is None:
                    break
                arm, ci, ix = pick
                pending.remove(pick)
                gpu = card["gpu"]
                tag = f"{EXPERIMENT}_{arm}_chunk{ci:03d}_g{gpu}_r1"
                if (P / "runs" / arm / tag).exists():
                    tag += f"_{int(time.time())}"
                (P / "controller_logs").mkdir(exist_ok=True)
                log = (P / "controller_logs" / (tag + ".log")).open("x")
                proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "shard", "--arm", arm,
                     "--gpu", str(gpu), "--tag", tag, "--indices", ",".join(map(str, ix))],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True)
                j = dict(tag=tag, arm=arm, gpu=gpu, chunk=ci, indices=ix, pid=proc.pid, started=time.time())
                state["jobs"].append(j)
                active.append((proc, j, log))
                last_launch = time.time()
                break  # one launch per sampling tick: honours the 45 s spacing policy
        state.update(updated=time.time(), pending=[(a, ci) for a, ci, _ in pending],
                     completed_count={arm: len(complete(arm)) for arm in RUN_ARMS})
        save(P / "scheduler_status.json", state)
        if pending or active:
            time.sleep(SAMPLE_S)
    done = {arm: len(complete(arm)) for arm in RUN_ARMS}
    if audit_failure:
        final = "needs_diagnosis_audit_failure"
    elif all(v == N for v in done.values()) and not failed:
        final = "complete"
    elif (P / "STOP_REQUEST").exists():
        final = "stopped"
    else:
        final = "needs_diagnosis"
    state.update(status=final, completed_count=done, finished=time.time())
    save(P / "scheduler_status.json", state)
    (P / "scheduler.lock").unlink(missing_ok=True)
    return int(state["status"] != "complete")


# --------------------------------------------------------------------------- #
def plan_dict():
    return dict(experiment=EXPERIMENT, role=CFG.get("role"), confirmatory=False, exploratory=True,
                banner=CFG["banner"], arms=RUN_ARMS,
                cheating_upper_bound_arms=[a for a in RUN_ARMS if ARMS[a]["oracle"]],
                episodes=N, chunk=CHUNK, jobs=len(jobs()), allowed_gpus=list(ALLOWED_GPUS),
                max_jobs_per_gpu={str(g): c for g, c in PER_GPU_CAP.items()},
                min_free_mib=MIN_FREE_MIB, launch_spacing_seconds=LAUNCH_SPACING_S,
                nvidia_smi_sample_seconds=SAMPLE_S,
                order_sha256=hashlib.sha256(json.dumps(identity_order()).encode()).hexdigest())


def dryrun():
    out = plan_dict()
    out["shards"] = []
    for arm, ci, ix in jobs():
        gpu = ALLOWED_GPUS[ci % len(ALLOWED_GPUS)]
        tag = f"{EXPERIMENT}_{arm}_chunk{ci:03d}_g{gpu}_r1"
        _, env, text = config(arm, gpu, tag, indices=ix)
        out["shards"].append(dict(
            arm=arm, chunk=ci, gpu=gpu, tag=tag, indices=ix,
            command=launch_command(arm, gpu, ix),
            launcher_patched=('--worker-script "$NAV3R_PCV_WORKER"' in text
                              and 'exec "$driver" "$NAV3R_PCV_RUNNER"' in text),
            oracle_gate_set=("NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM" in env),
            environment={k: v for k, v in sorted(env.items()) if k.startswith(("OBJECTNAV_", "NAV3R_"))}))
    assert all(s["launcher_patched"] for s in out["shards"])
    for s in out["shards"]:
        assert s["oracle_gate_set"] is bool(ARMS[s["arm"]]["oracle"]), s["arm"]
    return out


def selftest():
    eps = episodes()
    order = identity_order()
    assert sorted(order) == list(range(len(eps))), "the dispatch order must be a permutation"
    assert identity_order() == identity_order(), "the order must be deterministic"
    # scene balance: no scene may appear twice in a prefix before every other scene appeared once
    n_scenes = len({e["scene_id"] for e in eps})
    by_scene = defaultdict(int)
    for i in order[: min(len(order), n_scenes)]:
        by_scene[eps[i]["scene_id"]] += 1
    assert max(by_scene.values()) == 1 or n_scenes == 1, dict(by_scene)
    cs = chunks()
    assert sum(len(c) for c in cs) == len(eps) and len(cs) == -(-len(eps) // CHUNK)
    assert len(jobs()) == len(cs) * len(RUN_ARMS)
    # GPU placement policy
    cards = [dict(gpu=4, free=60000, util=0), dict(gpu=5, free=80000, util=0),
             dict(gpu=6, free=80000, util=90), dict(gpu=7, free=1000, util=0),
             dict(gpu=0, free=80000, util=0)]
    e = eligible(cards, [])
    # 7 is below min_free and 0 is not in the whitelist; the rest sort by (util, -free)
    assert [c["gpu"] for c in e] == [5, 4, 6], e
    assert eligible(cards, [4, 4, 4]) == [c for c in e if c["gpu"] != 4]   # cap 3 on GPU 4 respected
    assert eligible(cards, [5] * PER_GPU_CAP[5]) == [c for c in e if c["gpu"] != 5]
    assert MIN_FREE_MIB == 14 * 1024 and PER_GPU_CAP == {4: 3, 5: 5, 6: 5, 7: 5}
    assert LAUNCH_SPACING_S == 45.0 and SAMPLE_S == 30.0
    # the launcher patch must apply to both the worker and the runner
    for arm in RUN_ARMS:
        _, env, text = config(arm, ALLOWED_GPUS[0], "selftest_tag")
        assert '--worker-script "$NAV3R_PCV_WORKER"' in text
        assert 'exec "$driver" "$NAV3R_PCV_RUNNER"' in text
        assert env["OBJECTNAV_V26_TASK_ADAPTER"] == "" and env["OBJECTNAV_V183_ACTIVE_CLASS_SAFE"] == "0"
        assert ("NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM" in env) is bool(ARMS[arm]["oracle"])
        spec = json.loads(env["NAV3R_PCV_ARM_SPEC"])
        assert spec == ARMS[arm]
        assert (env["OBJECTNAV_V182B_BARE_ADAPTER"] == "1") is bool(ARMS[arm]["point_substrate"])
        # a non-oracle arm must not inherit the cheating gate from a dirty caller environment
        assert not any(k.startswith("NAV3R_PCV_") and k not in {
            "NAV3R_PCV_ARM", "NAV3R_PCV_ARM_SPEC", "NAV3R_PCV_WORKER", "NAV3R_PCV_RUNNER",
            "NAV3R_PCV_AUDIT_PATH", "NAV3R_PCV_PATCHED_SOURCE_PATH", "NAV3R_PCV_PATCHED_RUNNER_PATH",
            "NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM"} for k in env)
    # arm invariants declared by the package
    assert any(ARMS[a]["oracle"] for a in RUN_ARMS) or not CFG["allow_oracle_cheating_arm"]
    for a, s in ARMS.items():
        assert not (s["oracle"] and s["rerank"]), a
        assert not (s["oracle"] and s["point_substrate"]), a
        assert (s["scorer_zero"] or not s["rerank"]) == (not s["rerank"] or s["scorer_zero"])
        if s["scorer_zero"] or not (s["oracle"] or s["rerank"]):
            assert s["expect_exact_bare"] is True, a
        if s["oracle"]:
            assert s["policy"] == "mtu3d_baseline" and s["expect_exact_bare"] is False, a
    # audit gate
    good = dict(arm=RUN_ARMS[0], oracle=ARMS[RUN_ARMS[0]]["oracle"], rerank=ARMS[RUN_ARMS[0]]["rerank"],
                point_substrate=ARMS[RUN_ARMS[0]]["point_substrate"],
                goal_coordinates_used=ARMS[RUN_ARMS[0]]["oracle"], teacher_labels_used=False,
                navigation_outcomes_used=False, ground_exact_native=True, ground_max_abs_delta=0.0,
                active_class_object=False, write_observation=dict(disabled=True, max_applied=0.0),
                **{k: True for k in AUDIT_INVARIANTS})
    for k in AUDIT_INVARIANTS:
        bad = dict(good, **{k: False})
        try:
            next(iter([_check_row(RUN_ARMS[0], bad)]))
            raise SystemExit(f"audit gate missed a violated {k}")
        except AuditFailure:
            pass
    _check_row(RUN_ARMS[0], good)
    print(f"selftest OK: order/chunking/jobs, GPU caps {PER_GPU_CAP} min_free {MIN_FREE_MIB} MiB "
          f"spacing {LAUNCH_SPACING_S}s sample {SAMPLE_S}s, launcher double patch, arm invariants, audit gate")


def _check_row(arm, x):
    """The per-row half of arm_audited, factored out so selftest can exercise it directly."""
    spec = ARMS[arm]
    try:
        assert x["arm"] == arm and all(x[k] is True for k in AUDIT_INVARIANTS), x
        assert x["oracle"] is bool(spec["oracle"])
        assert x["rerank"] is bool(spec["rerank"])
        assert x["point_substrate"] is bool(spec["point_substrate"])
        assert x["goal_coordinates_used"] is bool(spec["oracle"])
        assert x["teacher_labels_used"] is False and x["navigation_outcomes_used"] is False
        if spec["expect_exact_bare"]:
            assert x["ground_exact_native"] is True and x["ground_max_abs_delta"] == 0.0
        if spec["point_substrate"]:
            assert x["write_observation"]["disabled"] is True
            assert x["write_observation"]["max_applied"] == 0.0
        if not x["active_class_object"]:
            assert x["ground_exact_native"] is True
    except (AssertionError, KeyError) as error:
        raise AuditFailure(str(error)[:500]) from error
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plan", "dryrun", "selftest", "smoke", "shard", "schedule"])
    p.add_argument("--arm")
    p.add_argument("--gpu", type=int)
    p.add_argument("--tag")
    p.add_argument("--indices")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--split")
    p.add_argument("--selection")
    a = p.parse_args()
    if a.mode == "plan":
        print(json.dumps(plan_dict(), indent=2))
    elif a.mode == "dryrun":
        d = dryrun()
        save(P / "dryrun.json", d)
        print(json.dumps({k: v for k, v in d.items() if k != "shards"}, indent=2))
        print(json.dumps(d["shards"][0], indent=2))
        print(f"[dryrun] {len(d['shards'])} shards rendered, nothing launched -> {P / 'dryrun.json'}")
    elif a.mode == "selftest":
        selftest()
    elif a.mode == "smoke":
        sys.exit(shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(",")], smoke=True,
                       max_steps=a.max_steps, split=a.split, selection=a.selection))
    elif a.mode == "shard":
        sys.exit(shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(",")]))
    else:
        sys.exit(schedule())
