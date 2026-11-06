"""E7 bare-route scheduler: 36 val scenes x 1 preregistered episode, BARE frozen MTU3D self-driven
route (policy mtu3d_baseline, no task adapter, no point adapter, no v183) with same-state capture,
followed per job by the semantic-instance GT step.  Resource-only placement (E1 run983 pattern).

  python run_routes.py plan                       # dispatch list + code-drift report, no launch
  python run_routes.py smoke --gpu 4              # one route (manifest index 0), 64 actions, GT step
  nohup python run_routes.py schedule > scheduler.log 2>&1 &   # the lead launches the full run
  python run_routes.py shard --gpu G --tag T --indices i,j,k    # (internal; one navigation job)
  python run_routes.py status                     # completeness / drift / E1 agreement, no launch

Rules (package_config.json):
  * GPU whitelist (default 4,5,6,7); <= jobs_per_gpu E7 jobs per card; a card is eligible only when
    nvidia-smi free memory minus the reservation of every job still warming up on it (an own job
    without its first per-decision audit row, or a job of a foreign scheduler listed in
    external_scheduler_status that started less than launch_spacing_s ago) is >= min_free_mib, and
    no own job was launched on that card within launch_spacing_s.  The reservation per job is
    max(per_job_mib, the peak measured by a validated smoke); the launcher samples
    nvidia-smi --query-compute-apps every gpu_sample_interval_s into <run>/gpu_samples.jsonl and
    stores the peak in completion.json.
  * STOP_REQUEST stops dispatch (in-flight jobs finish).  Only identities WITHOUT a complete record
    are dispatched (a chunk is re-issued minus its complete identities, manifest order kept); at most
    max_attempts_per_identity attempts; re-attempts are technical only, never outcome-driven; a
    complete episode is never re-navigated.  Duplicate complete records (manual re-runs) are resolved
    deterministically (first run directory in sorted order) and reported by `status`.
  * The executed code is the package snapshot pinned/scripts/ (worker, driver, launcher); the
    nav3r/integration modules the worker imports from the staging code root are SHA-checked at launch:
    drift is printed as a report by plan/status and refuses a launch (regenerate the package).
  * The scheduler never kills or renices anything and never reads an outcome.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text(encoding="utf-8"))
R = Path(CFG["runtime_root"])
C = Path(CFG["code_root"])
V2 = Path(CFG["v2_root"])
PIN = P / "pinned" / "scripts"
# package snapshot name -> code_sha256 key (the wrappers exec / the launcher pipes the SNAPSHOT)
PINNED = {
    "mtu3d_objectnav_worker.py": "scripts/mtu3d_objectnav_worker.py",
    "run_mtu3d_objectnav_ab.py": "scripts/run_mtu3d_objectnav_ab.py",
    "run_objectnav_v26_eval_h100.sh": "scripts/run_objectnav_v26_eval_h100.sh",
    "evaluate_v182b_offline_gate.py": "scripts/evaluate_v182b_offline_gate.py",
    "train_online_candidate_local_ptv3_mtu3d_v26.py": "scripts/train_online_candidate_local_ptv3_mtu3d_v26.py",
    "evaluate_e7_replay.py": "scripts/evaluate_e7_replay.py",
}
# files the navigation job imports LIVE from the staging code root (not snapshotted): drift refuses a launch
LAUNCH_CRITICAL = tuple(rel for rel in CFG["code_sha256"] if rel.startswith("nav3r/"))
ALLOWED_GPUS = tuple(int(g) for g in CFG["allowed_gpus"])
MAX_PER_GPU = int(CFG["jobs_per_gpu"])
MIN_FREE_MIB = int(CFG["min_free_mib"])
SMOKE_MAX_USED_MIB = int(CFG["smoke_max_used_mib"])
PER_JOB_MIB = int(CFG["per_job_mib"])
LAUNCH_SPACING_S = float(CFG["launch_spacing_s"])
GPU_SAMPLE_INTERVAL_S = float(CFG["gpu_sample_interval_s"])
MAX_ATTEMPTS = int(CFG["max_attempts_per_identity"])
EXTERNAL_STATUS = [R / rel for rel in CFG.get("external_scheduler_status", [])]
E1_PACKAGE = R / CFG["e1_package"]
CHUNK = int(CFG["chunk_size"])
N = int(CFG["episode_count"])
DRIVER_PY = R / "physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
UNUSED_ADAPTER = R / CFG["unused_adapter_cli_path"]
AUDIT_INVARIANTS = ("task_adapter_absent", "point_adapter_absent", "ground_exact_raw_bare", "og3d_exact_raw_bare",
                    "decision_exact_raw_bare", "frozen_versions_unchanged", "no_gradient_graph", "point_runtime_shadow")
DUPLICATE_RECORDS = []  # filled by read_records; reported by status


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(j, indent=2))
    os.replace(t, p)


def episodes():
    return json.loads((P / CFG["selection_file"]).read_text(encoding="utf-8"))["episodes"]


def chunks():
    """Manifest order (the v2 preregistered sha256 scene order), fixed chunks, no reshuffle."""
    ix = list(range(N))
    return [ix[i:i + CHUNK] for i in range(0, N, CHUNK)]


# ----------------------------------------------------------------------------- #
# Pinned code
# ----------------------------------------------------------------------------- #


def code_drift():
    """Pinned-vs-live SHA report.  `snapshot`: package copies that differ from their pin (tampered
    package -> refuse).  `live`: staging files that moved on since the package was generated; only the
    LAUNCH_CRITICAL ones (imported live by the job) refuse a launch, the rest is informational because
    the package executes its own snapshot."""
    out = dict(snapshot=[], live=[], launch_refused=False, refusing=[])
    for name, key in PINNED.items():
        p = PIN / name
        actual = sha(p) if p.is_file() else None
        if actual != CFG["code_sha256"][key]:
            out["snapshot"].append(dict(file=str(p), pinned=CFG["code_sha256"][key], actual=actual))
    for rel, pinned in CFG["code_sha256"].items():
        live = C / rel
        actual = sha(live) if live.is_file() else None
        if actual != pinned:
            out["live"].append(dict(file=rel, pinned=pinned, live=actual, launch_critical=rel in LAUNCH_CRITICAL))
    for rel, pinned in CFG["v2_module_sha256"].items():
        live = V2 / rel
        actual = sha(live) if live.is_file() else None
        if actual != pinned:
            out["live"].append(dict(file="v2:" + rel, pinned=pinned, live=actual, launch_critical=True))
    out["refusing"] = [x["file"] for x in out["snapshot"]] + [x["file"] for x in out["live"] if x["launch_critical"]]
    out["launch_refused"] = bool(out["refusing"])
    return out


def require_launchable():
    drift = code_drift()
    if drift["launch_refused"]:
        print(json.dumps(dict(code_drift=drift), indent=2), file=sys.stderr)
        raise SystemExit("E7 launch refused: pinned code drifted (%s); regenerate the package with make_bare_e7_package.py"
                         % ", ".join(drift["refusing"]))
    return drift


# ----------------------------------------------------------------------------- #
# Job configuration
# ----------------------------------------------------------------------------- #


def config(gpu, tag, *, kind="formal", root=None):
    """Environment + launcher text for one navigation job.  The SNAPSHOT of the generic v26 launcher is
    piped on stdin with three anchored substitutions: the driver and worker become the E7 wrappers and
    the capture root is appended.  Everything else is the byte-bound bare configuration of E1."""
    assert gpu in ALLOWED_GPUS, gpu
    assert kind in ("formal", "smoke")
    out = (root or (P / ("smoke_runs" if kind == "smoke" else "runs"))) / tag
    env = {k: v for k, v in os.environ.items() if not k.startswith((
        "OBJECTNAV_", "NAV3R_MATCHED_", "NAV3R_CPL_", "NAV3R_UNDERSTANDING_", "NAV3R_LONG_HISTORY_",
        "NAV3R_ACTIVE_SEMANTIC_", "NAV3R_BARE_", "NAV3R_E7_", "NAV3R_NO_TASK_"))}
    env.update(
        OBJECTNAV_V26_CODE_ROOT=str(C), OBJECTNAV_V26_EVAL_SELECTION=str(P / CFG["selection_file"]),
        OBJECTNAV_V26_EVAL_SPLIT="val", OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL="none",
        OBJECTNAV_V26_TASK_ADAPTER="", OBJECTNAV_V26_ADAPTER_REPORT="", OBJECTNAV_V182_AGGREGATE_REPORT="",
        OBJECTNAV_V183_ACTIVE_CLASS_SAFE="0", OBJECTNAV_V183_MECHANISM_REPORT="", OBJECTNAV_V182B_BARE_ADAPTER="0",
        OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY="0",
        OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="0", OBJECTNAV_V26_CHAIN_SMOKE="0",
        OBJECTNAV_V26_MAX_STEPS="64" if kind == "smoke" else "500",
        OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="defer_commit_until_translation",
        OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX="0",
        NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION="0",
        NAV3R_E7_BARE_ROUTE="1", NAV3R_E7_DRIVER=str(P / "driver_entry.py"), NAV3R_E7_WORKER=str(P / "worker_entry.py"),
        NAV3R_E7_CAPTURE_ROOT=str(out), NAV3R_E7_AUDIT_PATH=str(out / "actual_execution_audit.jsonl"),
        NAV3R_UNDERSTANDING_OUTPUT=str(out), NAV3R_LONG_HISTORY_RUN_KIND=kind,
        PYTHONDONTWRITEBYTECODE="1",  # never write __pycache__ into the pre-existing v2 / staging directories
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4")
    launcher = PIN / "run_objectnav_v26_eval_h100.sh"
    assert sha(launcher) == CFG["code_sha256"]["scripts/run_objectnav_v26_eval_h100.sh"], "launcher snapshot drifted"
    text = launcher.read_text(encoding="utf-8")
    for old, new in (
        ('--worker-script "$code/scripts/mtu3d_objectnav_worker.py"', '--worker-script "$NAV3R_E7_WORKER"'),
        ('exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\', 'exec "$driver" "$NAV3R_E7_DRIVER" \\'),
        ('  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"\n',
         '  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME" \\\n  --capture-training-root "$NAV3R_E7_CAPTURE_ROOT"\n'),
    ):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return out, env, text


# ----------------------------------------------------------------------------- #
# GPU observation (read-only): placement + per-job memory sampling
# ----------------------------------------------------------------------------- #


def nvidia_smi():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True)
    return [dict(zip(("gpu", "used", "free", "util"), map(int, l.split(",")))) for l in raw.splitlines() if l.strip()]


def eligible(cards, active_gpus, *, own_warming=None, foreign_warming=None, reserve_mib=0, last_launch=None, now=None,
             spacing_s=None):
    """Resource-only placement: whitelisted; < jobs_per_gpu own jobs; no own job still warming up on the
    card (no first audit row yet); no own launch on the card within spacing_s; free memory minus the
    reservation of foreign jobs still warming up >= min_free_mib.  Least-loaded first."""
    own_warming = own_warming or {}
    foreign_warming = foreign_warming or {}
    last_launch = last_launch or {}
    spacing_s = LAUNCH_SPACING_S if spacing_s is None else float(spacing_s)
    now = time.time() if now is None else float(now)
    out = []
    for c in sorted(cards, key=lambda c: (active_gpus.count(c["gpu"]), c["util"], -c["free"])):
        g = c["gpu"]
        if g not in ALLOWED_GPUS or active_gpus.count(g) >= MAX_PER_GPU:
            continue
        if own_warming.get(g, 0) > 0:
            continue
        if g in last_launch and now - float(last_launch[g]) < spacing_s:
            continue
        if c["free"] - int(reserve_mib) * int(foreign_warming.get(g, 0)) < MIN_FREE_MIB:
            continue
        out.append(c)
    return out


def reserve_mib():
    """Per-job memory reservation: the configured per_job_mib or the larger peak measured by a validated smoke."""
    value = PER_JOB_MIB
    for c in sorted((P / "smoke_runs").glob("*/completion.json")) if (P / "smoke_runs").exists() else []:
        try:
            j = json.loads(c.read_text())
        except (OSError, ValueError):
            continue
        peak = ((j.get("gpu_memory") or {}).get("peak_job_mib"))
        if j.get("validated") is True and peak:
            value = max(value, int(peak))
    return value


def foreign_warming_jobs(status_paths, *, now=None, spacing_s=None):
    """Jobs of other schedulers (E1 run983 status files: jobs[{gpu, started, finished?}]) that started
    less than spacing_s ago and have not finished: they may not have allocated their memory yet."""
    now = time.time() if now is None else float(now)
    spacing_s = LAUNCH_SPACING_S if spacing_s is None else float(spacing_s)
    counts = {}
    for path in status_paths:
        try:
            j = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if j.get("status") not in ("running", "failure_draining_inflight", "audit_failure_draining_inflight"):
            continue
        for job in j.get("jobs", []):
            if "finished" in job or "exit_code" in job:
                continue
            if now - float(job.get("started", 0)) < spacing_s:
                g = int(job["gpu"])
                counts[g] = counts.get(g, 0) + 1
    return counts


def descendants(root_pid, pid_ppid_pairs):
    """All PIDs in the process tree rooted at root_pid (root included)."""
    children = {}
    for pid, ppid in pid_ppid_pairs:
        children.setdefault(int(ppid), []).append(int(pid))
    seen, stack = set(), [int(root_pid)]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return seen


def job_memory(apps, gpu_uuid, pids):
    """Sum of used_memory over compute apps of the job's PIDs on one GPU; apps: [(uuid, pid, used_mib)]."""
    return int(sum(int(m) for u, p, m in apps if u == gpu_uuid and int(p) in pids))


def gpu_sample(root_pid, gpu):
    ps = subprocess.check_output(["ps", "-e", "-o", "pid=,ppid="], text=True)
    pairs = [tuple(int(x) for x in l.split()) for l in ps.splitlines() if l.strip()]
    pids = descendants(root_pid, pairs)
    uuids = dict(l.split(", ") for l in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).splitlines() if l.strip())
    uuid = uuids[str(gpu)]
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    apps = [tuple(x.strip() for x in l.split(",")) for l in raw.splitlines() if l.strip()]
    card = next(c for c in nvidia_smi() if c["gpu"] == gpu)
    return dict(time=time.time(), job_mib=job_memory(apps, uuid, pids), job_pids=sorted(int(p) for u, p, m in apps if u == uuid and int(p) in pids),
                gpu_used_mib=card["used"], gpu_free_mib=card["free"], gpu_apps=len([a for a in apps if a[0] == uuid]))


class GpuSampler(threading.Thread):
    """Read-only sampler of the job's own GPU memory (process tree) every interval seconds."""

    def __init__(self, root_pid, gpu, path, interval=GPU_SAMPLE_INTERVAL_S):
        super().__init__(daemon=True)
        self.root_pid, self.gpu, self.path, self.interval = int(root_pid), int(gpu), Path(path), float(interval)
        self.stop_event = threading.Event()
        self.peak = dict(peak_job_mib=0, peak_gpu_used_mib=0, samples=0, errors=0, interval_s=self.interval)

    def run(self):
        with self.path.open("a") as stream:
            while not self.stop_event.is_set():
                try:
                    s = gpu_sample(self.root_pid, self.gpu)
                    self.peak["peak_job_mib"] = max(self.peak["peak_job_mib"], s["job_mib"])
                    self.peak["peak_gpu_used_mib"] = max(self.peak["peak_gpu_used_mib"], s["gpu_used_mib"])
                    self.peak["samples"] += 1
                except Exception as error:  # noqa: BLE001 - observation only, never affects the job
                    s = dict(time=time.time(), error=repr(error))
                    self.peak["errors"] += 1
                stream.write(json.dumps(s) + "\n")
                stream.flush()
                self.stop_event.wait(self.interval)

    def finish(self):
        self.stop_event.set()
        self.join(timeout=30)
        return dict(self.peak)


# ----------------------------------------------------------------------------- #
# Records
# ----------------------------------------------------------------------------- #


def read_records(root, pattern, expected=None):
    """Complete records by identity.  Duplicates (an identity complete in two run directories) are
    resolved deterministically: the first run directory in sorted order wins; every duplicate is
    appended to DUPLICATE_RECORDS for `status`."""
    rows = {}
    for f in sorted(Path(root).glob(pattern)):
        for l in f.open():
            if not l.endswith("\n") or not l.strip():
                continue
            x = json.loads(l)
            if x.get("status") != "complete":
                continue
            k = x["identity_sha256"]
            if expected is not None and k not in expected:
                continue
            if k in rows:
                DUPLICATE_RECORDS.append(dict(identity=k, kept=rows[k]["_record_file"], ignored=str(f)))
                print(json.dumps(dict(warning="duplicate complete record ignored", identity=k[:12], kept=rows[k]["_record_file"], ignored=str(f))),
                      file=sys.stderr)
                continue
            x["_record_file"] = str(f)
            rows[k] = x
    return rows


def complete(root=None):
    expected = {e["identity_sha256"] for e in episodes()}
    return read_records(root or (P / "runs"), "*/rollout/records_*.jsonl", expected)


def attempts(root=None):
    """Number of navigation attempts per manifest index (formal runs), from runs/*/launch.json."""
    root = Path(root or (P / "runs"))
    counts = {}
    for f in sorted(root.glob("*/launch.json")) if root.exists() else []:
        try:
            j = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        for i in j.get("indices", []):
            counts[int(i)] = counts.get(int(i), 0) + 1
    return counts


def pending_items(root=None):
    """Manifest-order chunks restricted to identities without a complete record and with attempts left."""
    eps = episodes()
    done = complete(root)
    tried = attempts(root)
    out = []
    for c in chunks():
        rest = [i for i in c if eps[i]["identity_sha256"] not in done and tried.get(i, 0) < MAX_ATTEMPTS]
        if rest:
            out.append(rest)
    return out


def exhausted(root=None):
    eps = episodes()
    done = complete(root)
    tried = attempts(root)
    return [dict(index=i, identity=eps[i]["identity_sha256"][:12], attempts=tried[i]) for i in sorted(tried)
            if eps[i]["identity_sha256"] not in done and tried[i] >= MAX_ATTEMPTS]


def semantic_complete(run):
    done = run / "semantic_evaluation/evaluation_complete.json"
    if not done.exists():
        return False
    j = json.loads(done.read_text())
    return j.get("status") == "complete_snapshot" and j.get("source_rows_sha256") == sha(run / "rollout/paired_evaluation.jsonl")


# ----------------------------------------------------------------------------- #
# Informational E1 comparison (never affects validation or dispatch)
# ----------------------------------------------------------------------------- #


def e1_records(identities):
    """Complete E1 (bare 983, no shadow runtime) records for the given identities, first file wins."""
    found = {}
    if not E1_PACKAGE.is_dir():
        return found
    for f in sorted(E1_PACKAGE.glob("runs/*/rollout/records_*.jsonl")):
        for l in f.open():
            if not l.endswith("\n") or not l.strip():
                continue
            x = json.loads(l)
            k = x.get("identity_sha256")
            if x.get("status") == "complete" and k in identities and k not in found:
                found[k] = x
    return found


def compare_with_e1(record, e1):
    """Same identity, E1 bare route (no shadow runtime) vs E7 bare route (shadow capture): informational."""
    if e1 is None:
        return dict(available=False)
    return dict(available=True, e1_policy=e1.get("policy"), e1_record_schema=e1.get("schema"),
                e1_steps=e1.get("steps"), e7_steps=record.get("steps"), steps_equal=e1.get("steps") == record.get("steps"),
                stop_called_equal=bool(e1.get("stop_called")) == bool(record.get("stop_called")),
                decision_count_equal=e1.get("decision_count") == record.get("decision_count"),
                final_dtg_abs_delta_m=None if e1.get("final_dtg_m") is None or record.get("final_dtg_m") is None
                else abs(float(e1["final_dtg_m"]) - float(record["final_dtg_m"])),
                action_trace_equal=(e1.get("action_trace") == record.get("action_trace")) if ("action_trace" in e1 and "action_trace" in record) else None,
                e1_zplusm_runtime_used=e1.get("zplusm_runtime_used"), e7_zplusm_runtime_used=record.get("zplusm_runtime_used"))


def e1_agreement(records):
    e1 = e1_records(set(records))
    rows = {k: compare_with_e1(r, e1.get(k)) for k, r in records.items()}
    avail = [x for x in rows.values() if x["available"]]
    return dict(compared=len(avail), of=len(records),
                action_trace_equal=sum(1 for x in avail if x["action_trace_equal"] is True),
                steps_equal=sum(1 for x in avail if x["steps_equal"]), stop_called_equal=sum(1 for x in avail if x["stop_called_equal"]),
                per_identity={k[:12]: v for k, v in rows.items()}, informational_only=True, e1_package=str(E1_PACKAGE))


# ----------------------------------------------------------------------------- #
# Validation
# ----------------------------------------------------------------------------- #


def validate_run(run, indices, *, kind="formal"):
    """Post-job checks (CPU): records, audit rows, caches, GT labels.  Never outcome-based."""
    eps = episodes()
    expected = {eps[i]["identity_sha256"] for i in indices}
    records = read_records(run, "rollout/records_*.jsonl", expected)
    assert set(records) == expected, (sorted(expected - set(records)), "missing complete records")
    budget = 64 if kind == "smoke" else 500
    audit = [json.loads(l) for l in (run / "actual_execution_audit.jsonl").open() if l.endswith("\n")]
    rows = [json.loads(l) for l in (run / "rollout/paired_evaluation.jsonl").open() if l.strip()]
    for r in records.values():
        assert r["policy"] == "mtu3d_baseline" and r["shared_task_adapter"] is None and r["point_adapter_kind"] is None
        assert r["shared_task_adapter_checkpoint_sha256"] is None and r["point_adapter_checkpoint_sha256"] is None
        assert r["maximum_episode_steps"] == budget and r["initial_scan_steps"] == 12
        assert r["stop_called"] or r["steps"] == budget
        assert not r["official_goal_coordinates_passed_to_policy"] and not r["simulator_semantic_sensor_enabled"]
        assert r["zplusm_navigation_update_schedule"] == "defer_commit_until_translation"
        assert r["zplusm_runtime_used"] is True and r["point_fusion_evidence_mode"] == "none"
        k = r["identity_sha256"]
        a = [x for x in audit if x["identity_sha256"] == k]
        assert len(a) == r["decision_count"], (k, len(a), r["decision_count"])
        for x in a:
            assert all(x[key] is True for key in AUDIT_INVARIANTS) and x["arbitration_enabled"] is False and x["fusion_active"] is False
            assert Path(x["cache_path"]).is_file()
        rr = [x for x in rows if x["pair"]["episode_identity_sha256"] == k]
        assert len(rr) == r["decision_count"]
        for x in rr:
            assert x["pair"]["executed_equals_raw_bare_logits"] and x["pair"]["same_state"] and not x["pair"]["teacher_used_by_model"]
            assert x["long_history"]["initial_scan_actions"] == 12 and x["long_history"]["action_count"] < budget
            assert x["long_history"]["additional_actions"] == 0 and not x["long_history"]["uses_future_observations"]
        assert (run / "decision_caches").is_dir() or (run / "decision_caches_nopoint").is_dir()
        assert not (run / "rollout/teacher_labels.jsonl").exists(), "geodesic teacher must not be computed on E7 routes"
    if kind == "formal":
        assert semantic_complete(run)
        sensors = json.loads((run / "semantic_evaluation/sensor_audits.json").read_text())
        assert sensors and min(x["depth_fraction_within_1mm"] for x in sensors) >= .999
    return dict(records=len(records), natural_decisions=len(rows), audit_rows=len(audit),
                point_cache_states=sum(1 for x in rows if x["pair"]["point_cache_available"]),
                nopoint_states=sum(1 for x in rows if not x["pair"]["point_cache_available"]))


# ----------------------------------------------------------------------------- #
# Jobs
# ----------------------------------------------------------------------------- #


def launch_navigation(gpu, tag, indices, *, kind, root=None):
    prereg = json.loads((P / "preregistration.json").read_text())
    drift = require_launchable()
    for p, h in prereg["package_sha256"].items():
        assert sha(p) == h, ("package file changed after preregistration", p)
    assert indices and len(indices) == len(set(indices)) and all(0 <= i < N for i in indices)
    out, env, text = config(gpu, tag, kind=kind, root=root)
    out.mkdir(parents=True, exist_ok=False)
    command = ["bash", "-s", "--", "mtu3d_baseline", str(UNUSED_ADAPTER), str(gpu), ",".join(map(str, indices)), "rollout"]
    j = dict(gpu=gpu, indices=indices, kind=kind, started=time.time(), command=command, policy="mtu3d_baseline",
             task_adapter=None, point_adapter_loaded=False, v183=False, shadow_point_runtime=True,
             launcher_unused_adapter_path=str(UNUSED_ADAPTER), code_drift_informational=drift["live"],
             executed_snapshot={name: str(PIN / name) for name in ("mtu3d_objectnav_worker.py", "run_mtu3d_objectnav_ab.py", "run_objectnav_v26_eval_h100.sh")},
             environment={k: v for k, v in env.items() if k.startswith(("OBJECTNAV_", "NAV3R_", "PYTHONDONT"))})
    save(out / "launch.json", j)
    (out / "launcher_used.sh").write_text(text, encoding="utf-8")
    with (out / "navigation.log").open("x") as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j["pid"] = proc.pid
        save(out / "launch.json", j)
        sampler = GpuSampler(proc.pid, gpu, out / "gpu_samples.jsonl")
        sampler.start()
        proc.communicate(text.encode())
    j.update(navigation_exit=proc.returncode, navigation_finished=time.time(), gpu_memory=sampler.finish())
    save(out / "launch.json", j)
    return out, j


def run_semantic(out, gpu, j, *, max_rows=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MAGNUM_LOG="quiet", HABITAT_SIM_LOG="quiet",
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="4")
    cmd = [str(DRIVER_PY), str(P / "semantic_gt.py"), str(out)] + (["--max-rows", str(max_rows)] if max_rows else [])
    with (out / "semantic.log").open("x") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        j["semantic_pid"] = proc.pid
        sampler = GpuSampler(proc.pid, gpu, out / "gpu_samples.jsonl")
        sampler.start()
        j["semantic_exit"] = proc.wait()
    j["semantic_gpu_memory"] = sampler.finish()
    j["semantic_finished"] = time.time()
    return j["semantic_exit"]


def shard(gpu, tag, indices):
    """One navigation job (chunk) then its semantic GT step on the same GPU; exit 0 only when both
    completed and validated.  Complete identities are never re-navigated (the scheduler filters them;
    this guard refuses them too)."""
    eps = episodes()
    done = complete()
    already = [i for i in indices if eps[i]["identity_sha256"] in done]
    if already:
        raise SystemExit(f"refusing to re-navigate complete identities {already}")
    out, j = launch_navigation(gpu, tag, indices, kind="formal")
    done = complete()
    j["missing_indices"] = [i for i in indices if eps[i]["identity_sha256"] not in done]
    if j["navigation_exit"] == 0 and not j["missing_indices"]:
        run_semantic(out, gpu, j)
    try:
        j["validation"] = validate_run(out, indices, kind="formal")
        j["validated"] = True
    except Exception as error:  # noqa: BLE001 - recorded, never retried on outcome
        j["validated"] = False
        j["validation_error"] = repr(error)
    try:
        own = read_records(out, "rollout/records_*.jsonl", {eps[i]["identity_sha256"] for i in indices})
        j["e1_comparison"] = e1_agreement(own)
    except Exception as error:  # noqa: BLE001 - informational only
        j["e1_comparison"] = dict(error=repr(error))
    j["finished"] = time.time()
    save(out / "completion.json", j)
    return int(not j["validated"])


def first_audit_passed():
    for f in P.glob("runs/*/actual_execution_audit.jsonl"):
        for l in f.open():
            if not l.endswith("\n"):
                continue
            r = json.loads(l)
            assert all(r[k] is True for k in AUDIT_INVARIANTS) and r["arbitration_enabled"] is False
            return True
    return False


def audit_rows_of(tag):
    f = P / "runs" / tag / "actual_execution_audit.jsonl"
    if not f.exists():
        return 0
    return sum(1 for l in f.open() if l.endswith("\n"))


def schedule():
    pre = json.loads((P / "cpu_preflight.json").read_text())
    assert pre["passed"]
    assert (P / "preregistration.json").exists()
    require_launchable()
    with (P / "scheduler.lock").open("x") as f:
        f.write(str(os.getpid()))
    pending = pending_items()
    if (P / "STOP_REQUEST").exists():
        pending = []
    state = dict(status="running", pid=os.getpid(), started=time.time(), jobs=[], pending=pending,
                 jobs_per_gpu=MAX_PER_GPU, min_free_mib=MIN_FREE_MIB, allowed_gpus=list(ALLOWED_GPUS),
                 per_job_reserve_mib=reserve_mib(), launch_spacing_s=LAUNCH_SPACING_S, external_scheduler_status=[str(p) for p in EXTERNAL_STATUS],
                 already_complete=len(complete()), exhausted=exhausted())
    active = []
    failed = False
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
        audited = first_audit_passed()
        state["native_forward_audit_passed"] = audited
        if (P / "STOP_REQUEST").exists() and pending:
            state["stop_requested"] = time.time()
            pending = []
        if failed:
            state["status"] = "failure_draining_inflight"
            if not active:
                break
        elif pending and (not state["jobs"] or audited):
            now = time.time()
            own_warming = {}
            for _, j, _ in active:
                if audit_rows_of(j["tag"]) == 0:
                    own_warming[j["gpu"]] = own_warming.get(j["gpu"], 0) + 1
            last_launch = {}
            for j in state["jobs"]:
                last_launch[j["gpu"]] = max(last_launch.get(j["gpu"], 0), j["started"])
            foreign = foreign_warming_jobs(EXTERNAL_STATUS, now=now)
            state["placement"] = dict(own_warming=own_warming, foreign_warming=foreign, reserve_mib=state["per_job_reserve_mib"], at=now)
            choices = eligible(nvidia_smi(), [j["gpu"] for _, j, _ in active], own_warming=own_warming, foreign_warming=foreign,
                               reserve_mib=state["per_job_reserve_mib"], last_launch=last_launch, now=now)
            if not audited:
                choices = choices[:1]  # one job until the first per-decision audit row is seen
            for card in choices:
                if not pending:
                    break
                gpu = card["gpu"]
                ix = pending.pop(0)
                attempt = 1 + len([d for d in (P / "runs").glob(f"e7bare_chunk{ix[0]:02d}_*")]) if (P / "runs").exists() else 1
                tag = f"e7bare_chunk{ix[0]:02d}_g{gpu}_a{attempt}"
                while (P / "runs" / tag).exists():
                    attempt += 1
                    tag = f"e7bare_chunk{ix[0]:02d}_g{gpu}_a{attempt}"
                (P / "controller_logs").mkdir(exist_ok=True)
                log = (P / "controller_logs" / (tag + ".log")).open("x")
                proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "shard", "--gpu", str(gpu), "--tag", tag,
                                         "--indices", ",".join(map(str, ix))], env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                j = dict(tag=tag, gpu=gpu, indices=ix, pid=proc.pid, started=time.time(), card_at_launch=card)
                state["jobs"].append(j)
                active.append((proc, j, log))
                # one launch per card per iteration; the same card is judged again only after the
                # spacing interval and once the job has produced its first audit row
        state.update(updated=time.time(), pending=pending, completed_count=len(complete()))
        save(P / "scheduler_status.json", state)
        if pending or active:
            time.sleep(30)
    done = complete()
    state.update(status="complete" if len(done) == N and not failed else ("stopped" if (P / "STOP_REQUEST").exists() else "needs_diagnosis"),
                 completed_count=len(done), exhausted=exhausted(), duplicate_records=DUPLICATE_RECORDS, finished=time.time())
    save(P / "scheduler_status.json", state)
    (P / "scheduler.lock").unlink(missing_ok=True)
    return int(state["status"] != "complete")


def smoke(gpu, *, index=0, tag=None, max_rows=None):
    """One route (manifest index 0 by default), 64 actions, then the GT step; results under smoke_runs/.
    Launch only if the GPU reports < smoke_max_used_mib used (task rule).  Samples the job's GPU memory."""
    assert (P / "preregistration.json").exists(), "preflight.py first (preregistration before any route)"
    cards = {c["gpu"]: c for c in nvidia_smi()}
    assert gpu in ALLOWED_GPUS and cards[gpu]["used"] < SMOKE_MAX_USED_MIB, (gpu, cards.get(gpu))
    tag = tag or f"smoke_idx{index}_g{gpu}_{int(time.time())}"
    out, j = launch_navigation(gpu, tag, [index], kind="smoke")
    j["gpu_at_launch"] = cards[gpu]
    if j["navigation_exit"] == 0:
        run_semantic(out, gpu, j, max_rows=max_rows)
    try:
        j["validation"] = validate_run(out, [index], kind="smoke")
        j["validated"] = True
        done = json.loads((out / "semantic_evaluation/evaluation_complete.json").read_text())
        j["semantic_states_labelled"] = done["rows"]
        sensors = json.loads((out / "semantic_evaluation/sensor_audits.json").read_text())
        j["min_depth_alignment"] = min(x["depth_fraction_within_1mm"] for x in sensors)
        assert j["semantic_exit"] == 0 and done["rows"] >= 1 and j["min_depth_alignment"] >= .999
    except Exception as error:  # noqa: BLE001
        j["validated"] = False
        j["validation_error"] = repr(error)
    j["finished"] = time.time()
    j["scope"] = "64-action engineering smoke; excluded from every E7 endpoint"
    j["reserve_mib_after_this_smoke"] = max(PER_JOB_MIB, int((j.get("gpu_memory") or {}).get("peak_job_mib") or 0)) if j["validated"] else PER_JOB_MIB
    save(out / "completion.json", j)
    print(json.dumps({k: v for k, v in j.items() if k != "environment"}, indent=2))
    return int(not j["validated"])


def status():
    eps = episodes()
    done = complete()
    runs = sorted((P / "runs").glob("*")) if (P / "runs").exists() else []
    out = dict(complete_episodes=len(done), expected=N,
               missing_identities=[e["identity_sha256"][:12] for e in eps if e["identity_sha256"] not in done],
               pending_items=pending_items(), exhausted=exhausted(), attempts=attempts(),
               runs=[dict(tag=r.name, completion=json.loads((r / "completion.json").read_text()).get("validated") if (r / "completion.json").exists() else None,
                          semantic_complete=semantic_complete(r) if (r / "rollout/paired_evaluation.jsonl").exists() else False,
                          audit_rows=audit_rows_of(r.name),
                          peak_job_mib=(json.loads((r / "launch.json").read_text()).get("gpu_memory") or {}).get("peak_job_mib") if (r / "launch.json").exists() else None)
                     for r in runs if r.is_dir()],
               duplicate_records=DUPLICATE_RECORDS, stop_requested=(P / "STOP_REQUEST").exists(),
               per_job_reserve_mib=reserve_mib(), code_drift=code_drift())
    try:
        out["e1_agreement"] = {k: v for k, v in e1_agreement(done).items() if k != "per_identity"}
    except Exception as error:  # noqa: BLE001 - informational
        out["e1_agreement"] = dict(error=repr(error))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["plan", "schedule", "shard", "smoke", "status"])
    p.add_argument("--gpu", type=int, help="physical GPU index (must be whitelisted)")
    p.add_argument("--tag", help="shard: run directory name")
    p.add_argument("--indices", help="shard: comma-separated manifest indices")
    p.add_argument("--index", type=int, default=0, help="smoke: manifest index (default 0 = first scene)")
    p.add_argument("--max-rows", type=int, default=None, help="smoke: cap the number of labelled states")
    a = p.parse_args()
    if a.mode == "plan":
        print(json.dumps(dict(episodes=N, chunk=CHUNK, jobs=len(chunks()), chunks=chunks(), allowed_gpus=list(ALLOWED_GPUS),
                              jobs_per_gpu=MAX_PER_GPU, min_free_mib=MIN_FREE_MIB, per_job_reserve_mib=reserve_mib(), launch_spacing_s=LAUNCH_SPACING_S,
                              external_scheduler_status=[str(x) for x in EXTERNAL_STATUS], pending=pending_items(), exhausted=exhausted(),
                              code_drift=code_drift(), not_launched=True), indent=2))
        sys.exit(0)
    if a.mode == "status":
        sys.exit(status())
    if a.mode == "smoke":
        sys.exit(smoke(a.gpu, index=a.index, tag=a.tag, max_rows=a.max_rows))
    if a.mode == "shard":
        sys.exit(shard(a.gpu, a.tag, [int(i) for i in a.indices.split(",")]))
    sys.exit(schedule())
