#!/usr/bin/env python3
"""E7 same-state replay evaluator (bare_frame program, 2026-09-18).

Given an E7 bare-route package (36 self-driven routes of the BARE frozen MTU3D with per-decision
same-state caches) and its semantic-instance GT, compute the understanding table of the paper for
any set of readouts on EXACTLY the same states and candidate sets:

  bare            the executed raw bare MTU3D Ground logits (from the route rows; cross-checked
                  bitwise against the cached baseline on CPU for every state, and against a fresh
                  adapter-free forward when the point readouts are replayed)
  point_raw       v182b bare-frame reader, gate_mode="raw"      (forward_public_from_local_memory)
  point_public    v182b bare-frame reader, gate_mode="public"   (= Nav3R-new without v183)
  point_deployed  point_public + v183 active-class-safe arbitration (= Nav3R-new as deployed)

The point readouts are computed by replaying the cached batch + shadow local memory through the
runtime v182 system exactly as scripts/evaluate_v182b_offline_gate.py (E4) does: its
``load_checkpoint_payloads`` / ``build_system`` / ``payload_provenance_checks`` are imported from the
package-pinned snapshot (pinned/scripts/, SHA-checked against package_config.json), not duplicated.
Checkpoints trained in the historical v132 task-adapter frame are refused (no smoke override exists
here).  States without a quality-gated point cache reduce to the bare forward for every reader (the
deployed policy publishes the exact baseline there), and are marked as such.

Preregistration of the readout checkpoints: a formal point-readout evaluation REQUIRES
<package>/preregistration_amendment_readouts.json (schema nav3r-bare-frame-E7-readout-amendment/v1)
written before the evaluation starts, whose gate (and source) sha256 must equal the supplied
checkpoints; the amendment is copied into results.json.  ``--pipeline-smoke-only`` (with
--allow-partial, output under a path containing "smoke") exercises the point path without an
amendment; its outputs are stamped pipeline_smoke_only / numbers_meaningless and carry no decision rule.

Run selection: by default every <package>/runs/<dir> whose completion.json says validated=true
(superseded / failed attempt directories are skipped and listed); ``--run`` selects explicitly.  An
identity complete in two selected runs is an error.

Metrics and aggregation mirror publication/physbench_understanding_long_history36_combined_delivery_20260915_r1
(code/collect.py ``metrics`` copied verbatim; code/analyze.py ``compare``/``bootstrap``/``subset``
semantics): per state OSG-Acc/Top-1, MRR, Hit@3/5, nDCG@5, positive mass, positive-set NLL, AP,
pairwise AUC, Recall@3/5, margins; populations all_slots (unconditional OSG: observed AND Top-1),
observed_target (missing positive candidates count as failures), positive_candidates (probability
and ranking metrics defined); stages all/early/middle/late; scene macro average, paired common
scenes, paired scene bootstrap 10,000 draws seed 20260915.  Preregistered primary endpoint (program
PREREGISTRATION_ZH.md section 7): all-period observed-target same-state OSG-Acc paired difference
point_deployed - bare, non-inferiority if the 95 % CI lower bound >= -2 pp; a gain claim needs the
CI to exclude 0.  Exploratory: positive-set NLL, MRR, AP on positive-candidate states with
Bonferroni over the three (CIs at 1 - 0.05/3).
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

sys.dont_write_bytecode = True
SCHEMA = "nav3r-e7-bare-route-replay-evaluation/v2"
AMENDMENT_FILE = "preregistration_amendment_readouts.json"
AMENDMENT_SCHEMA = "nav3r-bare-frame-E7-readout-amendment/v1"
METRICS = ["top1", "mrr", "hit3", "hit5", "ndcg5", "positive_mass", "positive_nll", "average_precision", "pairwise_auc",
           "recall3", "recall5", "best_positive_margin", "standardized_best_positive_margin"]
PERCENT = {"top1", "hit3", "hit5", "recall3", "recall5", "proposal_recall", "observed_rate", "point_cache_rate"}
POINT_READOUTS = ("point_raw", "point_public", "point_deployed")
STAGES = ("all", "early", "middle", "late")
POPULATIONS = ("all_slots", "observed_target", "positive_candidates")
PRIMARY = dict(readout="point_deployed", stage="all", population="observed_target", metric="top1",
               non_inferiority_margin=-0.02, gain_rule="ci95 excludes 0")
EXPLORATORY = ("positive_nll", "mrr", "average_precision")
BONFERRONI = len(EXPLORATORY)
HERE = Path(__file__).resolve().parent
E4_FILE = "evaluate_v182b_offline_gate.py"
V26_FILE = "train_online_candidate_local_ptv3_mtu3d_v26.py"
E4_FUNCTIONS = ("load_checkpoint_payloads", "build_system", "payload_provenance_checks")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


# --------------------------------------------------------------------------- #
# Metrics: verbatim from the paper-table delivery (code/collect.py, metrics/tests).
# --------------------------------------------------------------------------- #


def metrics(scores, ids, positives):
    pos = set(positives) & set(ids)
    neg = set(ids) - pos
    x = np.array([-np.inf if v is None else v for v in scores], float)
    assert all(np.isfinite(x[i]) for i in ids)
    order = sorted(ids, key=lambda i: (-x[i], i))
    ranks = [j + 1 for j, i in enumerate(order) if i in pos]
    first = ranks[0] if ranks else None
    ideal = sum(1 / math.log2(i + 2) for i in range(min(5, len(pos))))
    dcg = sum(1 / math.log2(i + 2) for i, k in enumerate(order[:5]) if k in pos)

    def lse(ii):
        a = x[list(ii)]
        m = a.max()
        return float(m + np.log(np.exp(a - m).sum()))

    lp = lse(pos) - lse(ids) if pos else None
    out = dict(top1=float(first == 1), mrr=1 / first if first else 0., hit3=float(first is not None and first <= 3),
               hit5=float(first is not None and first <= 5), ndcg5=dcg / ideal if ideal else 0.,
               positive_mass=float(np.exp(lp)) if lp is not None else 0., positive_nll=-lp if lp is not None else None,
               average_precision=sum((j + 1) / r for j, r in enumerate(ranks)) / len(pos) if pos else 0.,
               recall3=sum(i in pos for i in order[:3]) / len(pos) if pos else 0.,
               recall5=sum(i in pos for i in order[:5]) / len(pos) if pos else 0.)
    if pos and neg:
        d = x[list(pos), None] - x[list(neg)][None, :]
        margin = float(max(x[list(pos)]) - max(x[list(neg)]))
        scale = float(np.std(x[ids]))
        out.update(pairwise_auc=float(np.mean((d > 0) + .5 * (d == 0))), best_positive_margin=margin,
                   standardized_best_positive_margin=margin / scale if scale > 1e-12 else 0.)
    else:
        out.update(pairwise_auc=None, best_positive_margin=None, standardized_best_positive_margin=None)
    return out


def metric_tests():
    x = metrics([3., 2., 1.], [0, 1, 2], [1, 2])
    assert x["top1"] == 0 and x["mrr"] == .5 and x["pairwise_auc"] == 0
    assert abs(x["average_precision"] - (.5 + 2 / 3) / 2) < 1e-12
    assert metrics([1., 1.], [0, 1], [1])["pairwise_auc"] == .5
    assert metrics([1., 2.], [0, 1], [])["positive_nll"] is None
    assert metrics([1., 2.], [0, 1], [0, 1])["pairwise_auc"] is None
    assert metrics([99., 2., 1.], [1, 2], [1])["top1"] == 1
    assert metrics([1000., -1000.], [0, 1], [1])["positive_nll"] == 2000.
    assert metrics([1., 2.], [0, 1], [])["top1"] == 0.  # missing positives: failure, never undefined


# --------------------------------------------------------------------------- #
# Aggregation: scene macro average, paired common scenes, paired scene bootstrap (analyze.py).
# --------------------------------------------------------------------------- #


def avg(xs):
    return float(np.mean(xs)) if xs else None


def bootstrap(d, *, replicates, seed, alpha=0.05):
    if not len(d):
        return None
    x = np.array(d, float)
    rng = np.random.default_rng(seed)
    sims = x[rng.integers(len(x), size=(replicates, len(x)))].mean(1)
    return np.quantile(sims, [alpha / 2, 1 - alpha / 2]).tolist()


def compare(left, right, *, replicates, seed, alpha=0.05):
    """left/right: lists of (scene, value); paired by scene, never by unequal route states."""
    aa = collections.defaultdict(list)
    bb = collections.defaultdict(list)
    for s, v in left:
        if v is not None:
            aa[s].append(float(v))
    for s, v in right:
        if v is not None:
            bb[s].append(float(v))
    common = sorted(set(aa) & set(bb))
    a = [avg(aa[s]) for s in common]
    b = [avg(bb[s]) for s in common]
    d = [y - x for x, y in zip(a, b)]
    return dict(baseline=avg(a), readout=avg(b), delta=avg(d), ci=bootstrap(d, replicates=replicates, seed=seed, alpha=alpha),
                ci_level=1 - alpha, scenes=len(common), baseline_states=sum(len(aa[s]) for s in common),
                readout_states=sum(len(bb[s]) for s in common),
                scene_scores={s: dict(baseline=avg(aa[s]), readout=avg(bb[s]), delta=avg(bb[s]) - avg(aa[s]), states=len(aa[s])) for s in common})


def subset(rows, population):
    return [r for r in rows if population == "all_slots" or (r["observed"] and (population == "observed_target" or r["positive"]))]


def panel(rows, readout, *, replicates, seed):
    scores = {}
    for k in METRICS:
        alpha = 0.05 / BONFERRONI if k in EXPLORATORY else 0.05
        scores[k] = compare([(r["scene"], r["values"]["bare"][k]) for r in rows], [(r["scene"], r["values"][readout][k]) for r in rows],
                            replicates=replicates, seed=seed, alpha=alpha)
        if k in EXPLORATORY:
            scores[k]["bonferroni"] = BONFERRONI
    scores["proposal_recall"] = compare([(r["scene"], float(r["positive"])) for r in rows], [(r["scene"], float(r["positive"])) for r in rows], replicates=replicates, seed=seed)
    scores["observed_rate"] = compare([(r["scene"], float(r["observed"])) for r in rows], [(r["scene"], float(r["observed"])) for r in rows], replicates=replicates, seed=seed)
    scores["point_cache_rate"] = compare([(r["scene"], float(r["point_cache_available"])) for r in rows], [(r["scene"], float(r["point_cache_available"])) for r in rows], replicates=replicates, seed=seed)
    return dict(states=len(rows), scenes=len({r["scene"] for r in rows}), metrics=scores,
                bare_top1_correct=int(sum(r["values"]["bare"]["top1"] for r in rows)),
                readout_top1_correct=int(sum(r["values"][readout]["top1"] for r in rows)),
                rescue=int(sum(r["values"]["bare"]["top1"] == 0 and r["values"][readout]["top1"] == 1 for r in rows)),
                harm=int(sum(r["values"]["bare"]["top1"] == 1 and r["values"][readout]["top1"] == 0 for r in rows)))


def decision_rules(panels, readouts):
    out = {}
    for readout in readouts:
        if readout == "bare":
            continue
        p = panels.get(f"{readout}/{PRIMARY['stage']}/{PRIMARY['population']}")
        if p is None:
            continue
        d = p["metrics"][PRIMARY["metric"]]
        ci = d["ci"]
        primary = dict(readout=readout, delta_pp=None if d["delta"] is None else 100 * d["delta"],
                       ci95_pp=None if ci is None else [100 * ci[0], 100 * ci[1]], scenes=d["scenes"], states=d["readout_states"],
                       non_inferior=None if ci is None else bool(ci[0] >= PRIMARY["non_inferiority_margin"]),
                       gain_claim_supported=None if ci is None else bool(ci[0] > 0),
                       harm_indicated=None if ci is None else bool(ci[1] < 0), rule=PRIMARY)
        exploratory = {}
        q = panels.get(f"{readout}/all/positive_candidates")
        for k in EXPLORATORY:
            e = q["metrics"][k] if q else None
            exploratory[k] = None if e is None or e["ci"] is None else dict(
                delta=e["delta"], ci=e["ci"], ci_level=e["ci_level"], bonferroni=BONFERRONI,
                excludes_zero=bool(e["ci"][0] > 0 or e["ci"][1] < 0), better_direction="lower" if k == "positive_nll" else "higher")
        out[readout] = dict(primary=primary, exploratory=exploratory)
    return out


def aggregation_tests():
    rows = []
    for scene in "ABCDEFGH":
        for j in range(4):
            observed = j != 3
            positive = observed and j != 2
            bare = 1.0 if (positive and j == 0) else 0.0
            pt = 1.0 if positive else 0.0
            rows.append(dict(scene=scene, observed=observed, positive=positive, point_cache_available=True,
                             values=dict(bare=dict({k: bare for k in METRICS}, positive_nll=None if not positive else 1.0),
                                         point_deployed=dict({k: pt for k in METRICS}, positive_nll=None if not positive else 0.5))))
    p = panel(subset(rows, "observed_target"), "point_deployed", replicates=200, seed=1)
    assert p["states"] == 24 and p["scenes"] == 8 and p["rescue"] == 8 and p["harm"] == 0
    d = p["metrics"]["top1"]
    assert abs(d["baseline"] - 1 / 3) < 1e-12 and abs(d["readout"] - 2 / 3) < 1e-12 and abs(d["delta"] - 1 / 3) < 1e-12
    assert d["ci"][0] <= d["delta"] <= d["ci"][1]
    q = panel(subset(rows, "positive_candidates"), "point_deployed", replicates=200, seed=1)
    assert q["states"] == 16 and q["metrics"]["positive_nll"]["delta"] == -0.5 and q["metrics"]["positive_nll"]["bonferroni"] == 3
    assert abs(q["metrics"]["positive_nll"]["ci_level"] - (1 - 0.05 / 3)) < 1e-12
    u = panel(subset(rows, "all_slots"), "point_deployed", replicates=200, seed=1)
    assert u["states"] == 32 and abs(u["metrics"]["top1"]["readout"] - 0.5) < 1e-12  # unconditional OSG counts unobserved as 0
    rules = decision_rules({"point_deployed/all/observed_target": p, "point_deployed/all/positive_candidates": q}, ["bare", "point_deployed"])
    r = rules["point_deployed"]["primary"]
    assert r["non_inferior"] is True and r["gain_claim_supported"] is True and r["harm_indicated"] is False
    # non-inferiority boundary: CI lower bound exactly -2 pp passes, below fails
    fake = dict(metrics={"top1": dict(delta=-0.01, ci=[-0.02, 0.0], scenes=8, readout_states=8)})
    assert decision_rules({"x/all/observed_target": fake}, ["x"])["x"]["primary"]["non_inferior"] is True
    fake["metrics"]["top1"]["ci"] = [-0.0201, 0.0]
    assert decision_rules({"x/all/observed_target": fake}, ["x"])["x"]["primary"]["non_inferior"] is False
    # paired-by-scene: a scene missing on one side is dropped from the comparison
    c = compare([("A", 1.0), ("B", 0.0)], [("A", 1.0)], replicates=10, seed=0)
    assert c["scenes"] == 1 and c["delta"] == 0.0


# --------------------------------------------------------------------------- #
# Pinned code (E4 helpers, v26 trainer) and the E4 argument namespace
# --------------------------------------------------------------------------- #


def load_pinned_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pinned_paths(package: Path | None):
    """The E4 evaluator and v26 trainer next to this file (package pinned/scripts/ or S/scripts)."""
    return dict(e4=HERE / E4_FILE, v26=HERE / V26_FILE)


def verify_pins(package: Path, e7, project_root: Path | None):
    """This evaluator and its E4/v26 siblings must equal the package pins; the nav3r/integration
    modules imported live from project_root must equal their pins (else refuse: regenerate the package)."""
    cfg = e7.CFG
    paths = pinned_paths(package)
    observed = {"scripts/evaluate_e7_replay.py": sha256_file(Path(__file__)), "scripts/" + E4_FILE: sha256_file(paths["e4"]),
                "scripts/" + V26_FILE: sha256_file(paths["v26"])}
    drift = [dict(file=k, pinned=cfg["code_sha256"][k], observed=v) for k, v in observed.items() if cfg["code_sha256"][k] != v]
    if project_root is not None:
        for rel, pinned in cfg["code_sha256"].items():
            if rel.startswith("nav3r/"):
                p = project_root / rel
                actual = sha256_file(p) if p.is_file() else None
                if actual != pinned:
                    drift.append(dict(file=rel, pinned=pinned, observed=actual))
    if drift:
        raise SystemExit("pinned code drifted; run the package copy (pinned/scripts/evaluate_e7_replay.py) against an unchanged code root, "
                         "or regenerate the package: " + json.dumps(drift))
    return observed


def make_e4_namespace(args) -> SimpleNamespace:
    """Every attribute E4's load_checkpoint_payloads / build_system read from their argparse namespace."""
    return SimpleNamespace(source_checkpoint=args.source_checkpoint, gate_checkpoint=args.gate_checkpoint,
                           stage2_checkpoint=args.stage2_checkpoint, sonata_checkpoint=args.sonata_checkpoint,
                           allow_v132_frame_checkpoint_for_pipeline_smoke=False, device=args.device, seed=args.seed,
                           mtu3d_root=args.mtu3d_root, stage2_checkpoint_profile="ovon",
                           training_report=list(args.training_report) if args.training_report else None)


def e4_namespace_attributes(e4_source: str) -> set[str]:
    """Names read as ``args.<name>`` inside the E4 functions this evaluator calls (AST scan)."""
    tree = ast.parse(e4_source)
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in E4_FUNCTIONS:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == "args":
                    names.add(sub.attr)
    return names


def e4_namespace_test(e4_path: Path):
    source = e4_path.read_text(encoding="utf-8")
    needed = e4_namespace_attributes(source)
    assert {"training_report", "gate_checkpoint", "source_checkpoint", "device", "seed", "mtu3d_root"} <= needed, needed
    fake = SimpleNamespace(source_checkpoint=None, gate_checkpoint=Path("x"), stage2_checkpoint=None, sonata_checkpoint=None,
                           device="cpu", seed=1, mtu3d_root=Path("m"), training_report=None)
    ns = make_e4_namespace(fake)
    missing = sorted(n for n in needed if not hasattr(ns, n))
    assert not missing, ("E4 reads attributes the E7 namespace lacks", missing)
    ns2 = make_e4_namespace(SimpleNamespace(**dict(vars(fake), training_report=[Path("a"), Path("b")])))
    assert ns2.training_report == [Path("a"), Path("b")]
    return dict(required=sorted(needed), e4=str(e4_path))


# --------------------------------------------------------------------------- #
# Readout preregistration amendment
# --------------------------------------------------------------------------- #


def load_amendment(package: Path, *, gate: Path | None, source: Path | None, started: float):
    path = package / AMENDMENT_FILE
    if not path.is_file():
        raise SystemExit(f"{path} missing: the v182b readout checkpoints (sha256) must be preregistered in this file "
                         "BEFORE the replay evaluation (or use --pipeline-smoke-only for a meaningless pipeline check)")
    j = json.loads(path.read_text(encoding="utf-8"))
    if j.get("schema") != AMENDMENT_SCHEMA:
        raise SystemExit(f"{path}: schema {j.get('schema')!r} != {AMENDMENT_SCHEMA!r}")
    if not path.stat().st_mtime < started:
        raise SystemExit(f"{path} was modified after this evaluation started")
    cps = j.get("checkpoints") or {}
    declared_gate = cps.get("gate") or {}
    declared_source = cps.get("source")
    if gate is None or not declared_gate.get("sha256"):
        raise SystemExit("the amendment must declare checkpoints.gate.sha256 and --gate-checkpoint must be supplied")
    observed = dict(gate=sha256_file(gate), source=sha256_file(source) if source is not None else None)
    if observed["gate"] != declared_gate["sha256"]:
        raise SystemExit(f"--gate-checkpoint sha256 {observed['gate']} != preregistered {declared_gate['sha256']}")
    if declared_source is None:
        if source is not None:
            raise SystemExit("the amendment declares no source checkpoint but --source-checkpoint was supplied")
    else:
        if source is None:
            raise SystemExit("the amendment declares a source checkpoint; supply --source-checkpoint")
        if observed["source"] != declared_source.get("sha256"):
            raise SystemExit(f"--source-checkpoint sha256 {observed['source']} != preregistered {declared_source.get('sha256')}")
    return dict(path=str(path), sha256=sha256_file(path), mtime=path.stat().st_mtime, content=j, observed=observed)


def amendment_tests():
    with tempfile.TemporaryDirectory(prefix="e7_amend_") as tmp:
        pkg = Path(tmp)
        gate = pkg / "gate.pt"
        gate.write_bytes(b"gate")
        src = pkg / "src.pt"
        src.write_bytes(b"src")
        started = time.time() + 5
        for bad in (None,):  # missing
            try:
                load_amendment(pkg, gate=gate, source=None, started=started)
                raise AssertionError("missing amendment accepted")
            except SystemExit:
                pass
        (pkg / AMENDMENT_FILE).write_text(json.dumps(dict(schema=AMENDMENT_SCHEMA, checkpoints=dict(gate=dict(sha256="0" * 64), source=None))))
        try:
            load_amendment(pkg, gate=gate, source=None, started=started)
            raise AssertionError("sha mismatch accepted")
        except SystemExit:
            pass
        (pkg / AMENDMENT_FILE).write_text(json.dumps(dict(schema=AMENDMENT_SCHEMA, checkpoints=dict(gate=dict(sha256=sha256_file(gate)), source=None))))
        a = load_amendment(pkg, gate=gate, source=None, started=started)
        assert a["observed"]["gate"] == sha256_file(gate)
        try:
            load_amendment(pkg, gate=gate, source=src, started=started)
            raise AssertionError("undeclared source accepted")
        except SystemExit:
            pass
        (pkg / AMENDMENT_FILE).write_text(json.dumps(dict(schema=AMENDMENT_SCHEMA, checkpoints=dict(gate=dict(sha256=sha256_file(gate)), source=dict(sha256=sha256_file(src))))))
        try:
            load_amendment(pkg, gate=gate, source=None, started=started)
            raise AssertionError("missing declared source accepted")
        except SystemExit:
            pass
        assert load_amendment(pkg, gate=gate, source=src, started=started)["observed"]["source"] == sha256_file(src)
        try:
            load_amendment(pkg, gate=gate, source=src, started=time.time() - 3600)
            raise AssertionError("amendment newer than the evaluation start accepted")
        except SystemExit:
            pass


# --------------------------------------------------------------------------- #
# Package reading
# --------------------------------------------------------------------------- #


def import_package(package: Path):
    sys.path.insert(0, str(package))
    import e7_support  # noqa: E402

    e7_support.import_v2()
    from long_history_support import SLOTS, select_rows  # noqa: E402

    return e7_support, SLOTS, select_rows


def select_runs(package: Path, explicit):
    """Validated attempt directories (completion.json validated=true) unless --run lists them."""
    if explicit:
        return [Path(r).resolve() for r in explicit], []
    chosen, skipped = [], []
    for p in sorted((package / "runs").glob("*")) if (package / "runs").exists() else []:
        if not p.is_dir():
            continue
        c = p / "completion.json"
        if not c.exists():
            skipped.append(dict(run=p.name, reason="no completion.json (running, crashed or superseded attempt)"))
            continue
        j = json.loads(c.read_text())
        if j.get("validated") is True:
            chosen.append(p)
        else:
            skipped.append(dict(run=p.name, reason="completion.json validated != true", error=j.get("validation_error")))
    return chosen, skipped


def select_runs_tests():
    with tempfile.TemporaryDirectory(prefix="e7_runs_") as tmp:
        pkg = Path(tmp)
        for name, completion in (("a_ok", dict(validated=True)), ("b_failed", dict(validated=False, validation_error="x")), ("c_running", None)):
            (pkg / "runs" / name).mkdir(parents=True)
            if completion is not None:
                (pkg / "runs" / name / "completion.json").write_text(json.dumps(completion))
        chosen, skipped = select_runs(pkg, None)
        assert [p.name for p in chosen] == ["a_ok"] and sorted(s["run"] for s in skipped) == ["b_failed", "c_running"]
        chosen, skipped = select_runs(pkg, [pkg / "runs" / "b_failed"])
        assert [p.name for p in chosen] == ["b_failed"] and skipped == []


def crosscheck_cache(st, e7, e4, *, stage2_sha, sonata_sha):
    """CPU: the cache the row points at must carry the same identity/decision and bitwise the same raw
    bare logits the executed row published (-inf -> None as pack_scores does); v26 caches must pass
    E4's provenance checks against the package weights."""
    import torch

    try:
        payload = torch.load(st["cache_path"], map_location="cpu", weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        payload = torch.load(st["cache_path"], map_location="cpu", weights_only=False)
    assert payload["episode_identity_sha256"] == st["identity"] and int(payload["decision_index"]) == int(st["decision"]), st["cache_path"]
    if st["cache_kind"] == "nopoint":
        assert payload["schema"] == e7.NOPOINT_SCHEMA and payload["local_memory"] is None and not payload["point_cache_available"]
        assert payload["rollout_policy"] == e7.BARE_POLICY and payload["collector_shared_task_adapter_sha256"] is None
    else:
        prov = e4.payload_provenance_checks(payload, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
        assert prov["passed"] and payload["split"] == "val", (st["cache_path"], prov)
    for key, row in (("baseline_ground_logits", st["bare_scores"]), ("baseline_decision_logits", st["bare_decision"])):
        cached = payload[key].detach().float().reshape(-1).numpy()
        expect = np.array([-np.inf if v is None else v for v in row], np.float32)
        assert cached.shape == expect.shape and np.array_equal(np.where(np.isfinite(cached), cached, -np.inf), expect), \
            (st["cache_path"], key, "route row logits != cached baseline")
    return dict(schema=payload["schema"], rollout_policy=payload.get("rollout_policy"))


def read_states(package: Path, run_dirs: list[Path], *, allow_partial: bool, crosscheck=None):
    e7, SLOTS, select_rows = import_package(package)
    expected = {e["identity_sha256"]: e for e in e7.selection()["episodes"]}
    states = []
    episodes = {}
    audits = []
    missing = []
    for run in run_dirs:
        rows_path = run / "rollout/paired_evaluation.jsonl"
        if not rows_path.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(rows_path)
        all_rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
        for row in all_rows:
            q = row["pair"]
            assert q["schema"] == e7.PAIR_SCHEMA and q["same_state"] and not q["teacher_used_by_model"]
            assert q["rollout_policy"] == e7.BARE_POLICY and q["executed_arm"] == "bare" and q["executed_equals_raw_bare_logits"]
            assert q["bare"] == q["raw_bare"], "executed row logits != raw bare clones"
            assert not q["task_adapter_used"] and not q["point_adapter_used"] and not q["v183_used"]
            lh = row["long_history"]
            slot = next((i for i, (lo, hi) in enumerate(SLOTS) if lo <= lh["action_count"] < hi), None)
            assert lh["slot"] == slot and not lh["uses_future_observations"] and lh["additional_actions"] == 0
        selected = select_rows(all_rows)
        lookup = {(r["pair"]["episode_identity_sha256"], r["pair"]["decision_index"]): r for r in selected}
        done_path = run / "semantic_evaluation/evaluation_complete.json"
        if not done_path.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(done_path)
        done = json.loads(done_path.read_text())
        assert done["source_rows_sha256"] == sha256_file(rows_path), "labels were computed from different rows"
        assert done["status"] == "complete_snapshot" or allow_partial
        sensors = json.loads((run / "semantic_evaluation/sensor_audits.json").read_text())
        assert sensors and min(x["depth_fraction_within_1mm"] for x in sensors) >= .999
        labels = [json.loads((run / "semantic_evaluation" / name).read_text()) for name in done["results"]]
        exe = [json.loads(l) for l in (run / "actual_execution_audit.jsonl").open() if l.endswith("\n")]
        assert all(x["ground_exact_raw_bare"] is True and x["og3d_exact_raw_bare"] is True and x["decision_exact_raw_bare"] is True
                   and x["task_adapter_absent"] is True and x["fusion_active"] is False for x in exe)
        assert len(exe) == len(all_rows)
        audits.append(dict(run=run.name, natural_decisions=len(all_rows), selected_states=len(selected), labelled_states=len(labels),
                           sensor_frames=len(sensors), min_depth_alignment=min(x["depth_fraction_within_1mm"] for x in sensors),
                           audit_rows=len(exe)))
        for x in labels:
            row = lookup[(x["identity"], x["decision_index"])]
            q = row["pair"]
            assert q["cache_sha256"] == x["source_pair_sha256"] and x["gt_loaded_after_predictions"]
            ids = [i for i, (v, o) in enumerate(zip(q["candidate_valid"], q["candidate_is_object"])) if v and o]
            pos = x["positive_candidates"] if x["observed_target"] else []
            assert set(pos) <= set(ids)
            st = dict(route="bare_route", run=run.name, identity=x["identity"], scene=x["scene"], category=x["category"],
                      decision=x["decision_index"], slot=x["long_history"]["slot"], stage=x["long_history"]["stage"],
                      action_count=x["long_history"]["action_count"], observed=bool(x["observed_target"]),
                      visible=bool(x["current_target_visible"]), positive=bool(pos), candidate_count=len(ids),
                      positive_count=len(pos), views=x["unique_model_input_views"],
                      support_match_fraction=x["support_match_fraction"],
                      unknown_label_count=sum(c.get("unknown_might_change_target_label", False) for c in x["candidates"]),
                      point_cache_available=bool(q["point_cache_available"]), cache_kind=q["cache_kind"],
                      cache_path=q["cache_path"], cache_sha256=q["cache_sha256"], candidate_ids=ids, positives=pos,
                      bare_scores=q["bare"]["ground_logits"], bare_decision=q["bare"]["decision_logits"],
                      label_bare_top1=int(x["arms"]["bare"]["observed_target_grounding_correct"]),
                      source_label=str((run / "semantic_evaluation" / f"{x['identity']}_{x['decision_index']:04d}.json")))
            if crosscheck is not None:
                assert sha256_file(st["cache_path"]) == st["cache_sha256"], st["cache_path"]
                st["cache_crosscheck"] = crosscheck(st)
            states.append(st)
        chosen = {(r["pair"]["episode_identity_sha256"], r["long_history"]["slot"]) for r in selected}
        for f in run.glob("rollout/records_*.jsonl"):
            for l in f.read_text().splitlines():
                if not l.strip():
                    continue
                r = json.loads(l)
                if r.get("status") != "complete":
                    continue
                k = r["identity_sha256"]
                assert k in expected, k
                if k in episodes:
                    raise SystemExit(f"identity {k[:12]} is complete in two selected runs ({episodes[k]['run']} and {run.name}); "
                                     "select the attempt directories explicitly with --run")
                assert r["policy"] == "mtu3d_baseline" and r["shared_task_adapter"] is None and r["point_adapter_kind"] is None
                assert r["initial_scan_steps"] == 12 and not r["official_goal_coordinates_passed_to_policy"] and not r["simulator_semantic_sensor_enabled"]
                episodes[k] = dict(identity=k, run=run.name, scene=r["scene_id"], category=r["object_category"], steps=r["steps"], stop_called=r["stop_called"],
                                   final_dtg_m=r["final_dtg_m"], initial_dtg_m=r["initial_dtg_m"], path_length_m=r["path_length_m"],
                                   decision_count=r["decision_count"], maximum_episode_steps=r["maximum_episode_steps"],
                                   stop_sr025=int(r["stop_called"] and r["final_dtg_m"] <= .25))
                for i, (lo, hi) in enumerate(SLOTS):
                    if (k, i) not in chosen:
                        missing.append(dict(identity=k, scene=r["scene_id"], slot=i,
                                            reason="terminated_at_or_before_slot_start" if r["steps"] <= lo else "no_natural_decision_in_slot"))
    if not allow_partial:
        assert set(episodes) == set(expected), (len(episodes), "routes incomplete")
    return states, episodes, audits, missing, e7


# --------------------------------------------------------------------------- #
# Point readouts by replay (E4 helpers)
# --------------------------------------------------------------------------- #


def replay_point_readouts(args, states, e7, e4, v26):
    """Fill state['point_scores'][readout] for the v182b reader; checks are asserted per state."""
    sys.path[:0] = [str(args.project_root.resolve()), str(args.mtu3d_root.resolve())]
    import torch
    from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import apply_v183_active_class_safe_arbitration

    ns = make_e4_namespace(args)
    checkpoints = e4.load_checkpoint_payloads(ns)
    report = checkpoints["report"]
    assert report["frame"] == "bare_frame" and not report["pipeline_smoke_only"], report
    for key in ("source_checkpoint", "gate_checkpoint"):
        entry = report.get(key)
        if entry is not None:
            assert entry["frame_evidence"]["shared_task_adapter_sha256"] is None and entry["frame_evidence"]["reference_frame"] == "bare_mtu3d", (key, entry)
    model = e4.build_system(ns, checkpoints, v26)
    system = model["system"]
    device = model["device"]
    stage2_sha = report["stage2_checkpoint_sha256"]
    sonata_sha = report["sonata_checkpoint_sha256"]
    checks = collections.Counter()
    started = time.time()

    def scores_of(output):
        flat = output["ground_logits"].detach().cpu().float().reshape(-1)
        return [float(v) if torch.isfinite(v) else None for v in flat]

    with torch.no_grad():
        for position, st in enumerate(states):
            payload = torch.load(st["cache_path"], map_location="cpu", weights_only=False)
            assert sha256_file(st["cache_path"]) == st["cache_sha256"]
            batch = v26.nested_to(payload["batch"], device)
            baseline = {"ground_logits": payload["baseline_ground_logits"].to(device), "og3d_logits": payload["baseline_ground_logits"].to(device),
                        "decision_logits": payload["baseline_decision_logits"].to(device)}
            pair_scores = np.array([-np.inf if v is None else v for v in st["bare_scores"]], np.float32)
            cached = baseline["ground_logits"].detach().cpu().reshape(-1).numpy()
            assert np.array_equal(np.where(np.isfinite(cached), cached, -np.inf), pair_scores), "route row bare logits != cached baseline"
            fresh = system.navigation_model(v26.clone_tensors(batch))
            assert torch.equal(fresh["ground_logits"], baseline["ground_logits"]) and torch.equal(fresh["decision_logits"], baseline["decision_logits"]), "fresh bare forward != cached baseline"
            checks["fresh_baseline_exact"] += 1
            if st["cache_kind"] == "nopoint":
                assert payload["schema"] == e7.NOPOINT_SCHEMA and payload["local_memory"] is None and not payload["point_cache_available"]
                st["point_scores"] = {r: list(st["bare_scores"]) for r in POINT_READOUTS}
                st["replay"] = dict(point_cache=False, reduces_to_bare=True, v183_accept=None)
                checks["nopoint_reduced_to_bare"] += 1
            else:
                prov = e4.payload_provenance_checks(payload, stage2_sha=stage2_sha, sonata_sha=sonata_sha)
                assert prov["passed"] and payload["split"] == "val", prov
                local = v26.nested_to(payload["local_memory"], device)
                local["reconstruction_quality"] = dict(payload["reconstruction_quality"])
                memory = v26.clone_tensors(dict(local))
                assert "goal_category_index" not in memory
                raw = system.forward_public_from_local_memory(batch, memory, baseline_output=baseline, gate_mode="raw")
                public = system.forward_public_from_local_memory(batch, memory, baseline_output=baseline, gate_mode="public")
                deployed = apply_v183_active_class_safe_arbitration(batch=batch, baseline_output=baseline, point_output=public, decision_index=int(st["decision"]))
                zero = v26.clone_tensors(v26.zero_ptv3_backbone(local))
                zero_raw = system.forward_public_from_local_memory(batch, zero, baseline_output=baseline, gate_mode="raw")
                zero_public = system.forward_public_from_local_memory(batch, zero, baseline_output=baseline, gate_mode="public")
                assert v26.logits_bitwise_equal(zero_raw, baseline) and v26.logits_bitwise_equal(zero_public, baseline), "PTv3-zero != baseline"
                assert torch.equal(deployed["decision_logits"], baseline["decision_logits"]), "v183 must keep the baseline Decision"
                checks["ptv3_zero_exact"] += 1
                st["point_scores"] = dict(point_raw=scores_of(raw), point_public=scores_of(public), point_deployed=scores_of(deployed))
                st["replay"] = dict(point_cache=True, reduces_to_bare=False,
                                    v183_accept=bool(deployed["nav3r_v183_accept_point_branch"].reshape(-1)[0].item()),
                                    public_ground_max_abs_delta=float(torch.nan_to_num((public["ground_logits"] - baseline["ground_logits"]).abs(), nan=0.0, posinf=0.0, neginf=0.0).max()),
                                    public_decision_argmax_changed=bool(public["decision_logits"].argmax(-1).ne(baseline["decision_logits"].argmax(-1)).any()))
            if (position + 1) % 25 == 0 or position + 1 == len(states):
                print(f"[e7-replay] {position + 1}/{len(states)} states, {time.time() - started:.0f}s", flush=True)
    assert v26.frozen_module_state_sha256(system.navigation_model) == model["report"]["frozen_mtu3d_state_sha256_before"]
    return dict(checkpoints=report, system=model["report"], checks=dict(checks), seconds=time.time() - started)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def markdown(result):
    def f(v, pc):
        return "undefined" if v is None else (f"{100 * v:.2f}%" if pc else f"{v:.4f}")

    def d(v, pc):
        return "undefined" if v is None else (f"{100 * v:+.2f}pp" if pc else f"{v:+.4f}")

    lines = ["# E7 same-state understanding replay (bare route)", ""]
    if result.get("pipeline_smoke_only"):
        lines += ["**PIPELINE SMOKE ONLY: numbers meaningless, no decision rule, not an E7 result.**", ""]
    lines += [f"States {result['coverage']['states']} / scenes {result['coverage']['scenes']} / episodes {result['coverage']['episodes']}; "
              f"observed-target states {result['coverage']['observed_states']}; positive-candidate states {result['coverage']['positive_states']}; "
              f"states with a point cache {result['coverage']['point_cache_states']}.", "",
              f"Readouts: {', '.join(result['readouts'])}. Aggregation: {result['aggregation']}.", ""]
    for readout in result["readouts"]:
        if readout == "bare":
            continue
        lines += [f"## {readout} vs bare", "", "|stage|population|metric|bare|readout|delta|CI|states/scenes|rescue/harm|", "|---|---|---|---:|---:|---:|---|---:|---:|"]
        for stage in STAGES:
            for pop in POPULATIONS:
                p = result["panels"].get(f"{readout}/{stage}/{pop}")
                if p is None:
                    continue
                for k in (["top1"] if pop != "positive_candidates" else ["top1", "positive_nll", "mrr", "average_precision", "positive_mass", "pairwise_auc"]):
                    m = p["metrics"][k]
                    pc = k in PERCENT
                    ci = m["ci"]
                    ci_text = "undefined" if ci is None else (f"[{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]pp" if pc else f"[{ci[0]:+.4f}, {ci[1]:+.4f}]") + f" ({100 * m['ci_level']:.2f}%)"
                    lines.append(f"|{stage}|{pop}|{k}|{f(m['baseline'], pc)}|{f(m['readout'], pc)}|{d(m['delta'], pc)}|{ci_text}|{m['readout_states']}/{m['scenes']}|{p['rescue']}/{p['harm']}|")
        lines.append("")
        rule = result["decision_rules"].get(readout)
        if rule:
            lines += ["```json", json.dumps(rule, indent=2), "```", ""]
    if result["readouts"] == ["bare"]:
        p = result["panels"]["bare/all/observed_target"]
        lines += ["## bare only", "", f"observed-target OSG-Acc (scene macro): {f(p['metrics']['top1']['baseline'], True)} on {p['states']} states / {p['scenes']} scenes; "
                  f"unconditional OSG over all sampled states: {f(result['panels']['bare/all/all_slots']['metrics']['top1']['baseline'], True)}.", ""]
    lines += ["Definitions mirror the paper table (collect.py metrics, analyze.py compare/bootstrap); the primary endpoint is the all-period "
              "observed-target same-state OSG-Acc paired difference point_deployed - bare with non-inferiority at a 95 % CI lower bound >= -2 pp; "
              "NLL/MRR/AP are exploratory with Bonferroni over three tests.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, help="E7 package directory (holds package_config.json, selection, runs/)")
    parser.add_argument("--run", type=Path, action="append", help="explicit run directory (repeatable); default: <package>/runs/* with completion.json validated=true")
    parser.add_argument("--out", type=Path, help="new output directory (must not exist)")
    parser.add_argument("--allow-partial", action="store_true", help="accept incomplete routes / partial GT snapshots (smoke only)")
    parser.add_argument("--pipeline-smoke-only", action="store_true",
                        help="exercise the point-readout path without a readout amendment; requires --allow-partial and an --out path containing 'smoke'; "
                             "outputs are stamped pipeline_smoke_only / numbers_meaningless and carry no decision rule")
    parser.add_argument("--source-checkpoint", type=Path, help="v182b bare-frame phase-A source checkpoint (optional when embedded in the gate)")
    parser.add_argument("--gate-checkpoint", type=Path, help="v182b bare-frame phase-B gate checkpoint; enables point_raw/point_public/point_deployed")
    parser.add_argument("--training-report", type=Path, action="append", help="explicit training report(s) for E4's checkpoint/report matching (default: training_report.json beside each checkpoint)")
    parser.add_argument("--project-root", type=Path, help="staging code root S (nav3r/integration modules; SHA-checked against the package pins)")
    parser.add_argument("--mtu3d-root", type=Path, help="default <project-root>/third_party/MTU3D")
    parser.add_argument("--stage2-checkpoint", type=Path, help="frozen MTU3D stage-2 checkpoint (identity check)")
    parser.add_argument("--sonata-checkpoint", type=Path, help="frozen Sonata/PTv3 checkpoint (identity check)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260918)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260915)
    parser.add_argument("--skip-cache-crosscheck", action="store_true", help="dry-run style: do not torch.load every cache for the bitwise row-vs-cache check")
    parser.add_argument("--self-test", action="store_true", help="CPU unit tests of metrics/aggregation/decision rules/E4 namespace/amendment/run selection; nothing else")
    parser.add_argument("--dry-run", action="store_true", help="list the runs/states that would be evaluated; nothing written")
    args = parser.parse_args(argv)
    started = time.time()
    if args.self_test:
        metric_tests()
        aggregation_tests()
        amendment_tests()
        select_runs_tests()
        e4 = e4_namespace_test(pinned_paths(None)["e4"])
        print(json.dumps(dict(self_test="passed", metrics=METRICS, primary=PRIMARY, exploratory=list(EXPLORATORY), bonferroni=BONFERRONI,
                              e4_namespace=e4, amendment_file=AMENDMENT_FILE)))
        return 0
    metric_tests()
    if args.package is None:
        raise SystemExit("--package is required")
    package = args.package.resolve()
    run_dirs, skipped_runs = select_runs(package, args.run)
    e7_probe, _, _ = import_package(package)
    point = args.gate_checkpoint is not None or args.source_checkpoint is not None
    if point and args.project_root is None:
        raise SystemExit("--project-root is required for point readouts")
    if args.pipeline_smoke_only and not args.allow_partial:
        raise SystemExit("--pipeline-smoke-only requires --allow-partial")
    pins = verify_pins(package, e7_probe, args.project_root.resolve() if args.project_root is not None else None)
    e4 = load_pinned_module("e7_pinned_evaluate_v182b_offline_gate", pinned_paths(package)["e4"])
    weights = e7_probe.CFG["weights"]
    stage2_sha = weights["mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"]
    sonata_sha = weights["ptv3/checkpoints/sonata.pth"]
    crosscheck = None if (args.dry_run or args.skip_cache_crosscheck) else (lambda st: crosscheck_cache(st, e7_probe, e4, stage2_sha=stage2_sha, sonata_sha=sonata_sha))
    states, episodes, audits, missing, e7 = read_states(package, run_dirs, allow_partial=args.allow_partial, crosscheck=crosscheck)
    if not states:
        raise SystemExit("no labelled states found")
    readouts = ["bare"]
    replay_report = None
    amendment = None
    if point:
        args.mtu3d_root = args.mtu3d_root or (args.project_root / "third_party/MTU3D")
        readouts += list(POINT_READOUTS)
        if args.pipeline_smoke_only:
            amendment = dict(applied=False, reason="pipeline smoke only; numbers meaningless")
        else:
            amendment = load_amendment(package, gate=args.gate_checkpoint, source=args.source_checkpoint, started=started)
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, runs=[str(r) for r in run_dirs], skipped_runs=skipped_runs, states=len(states), episodes=len(episodes), readouts=readouts,
                              point_cache_states=sum(s["point_cache_available"] for s in states), missing_slots=len(missing), audits=audits,
                              cache_crosscheck="skipped (dry-run)", amendment=amendment, pins=pins), indent=2))
        return 0
    if args.out is None:
        raise SystemExit("--out is required")
    assert not args.out.exists(), "choose an unused output directory"
    if args.pipeline_smoke_only and "smoke" not in str(args.out.resolve()).lower():
        raise SystemExit("--pipeline-smoke-only outputs must go under a path containing 'smoke'")
    if readouts != ["bare"]:
        v26 = load_pinned_module("e7_pinned_train_online_candidate_local_ptv3_mtu3d_v26", pinned_paths(package)["v26"])
        replay_report = replay_point_readouts(args, states, e7, e4, v26)
    rows = []
    for st in states:
        values = {"bare": metrics(st["bare_scores"], st["candidate_ids"], st["positives"])}
        assert values["bare"]["top1"] == st["label_bare_top1"], "bare Top-1 disagrees with the GT step's own argmax"
        for r in readouts:
            if r != "bare":
                values[r] = metrics(st["point_scores"][r], st["candidate_ids"], st["positives"])
        rows.append(dict({k: v for k, v in st.items() if k not in ("bare_scores", "point_scores", "candidate_ids", "positives", "bare_decision")},
                         values=values, unconditional_osg={r: int(st["observed"] and values[r]["top1"] == 1) for r in readouts}))
    panels = {}
    for readout in readouts:
        for stage in STAGES:
            base = [r for r in rows if stage == "all" or r["stage"] == stage]
            for pop in POPULATIONS:
                panels[f"{readout}/{stage}/{pop}"] = panel(subset(base, pop), readout, replicates=args.bootstrap_replicates, seed=args.bootstrap_seed)
    rules = decision_rules(panels, readouts)
    if args.pipeline_smoke_only:
        rules = dict(suppressed="pipeline_smoke_only: numbers meaningless, no decision rule")
    result = dict(schema=SCHEMA, created=time.time(), package=str(package), runs=[str(r) for r in run_dirs], skipped_runs=skipped_runs, readouts=readouts,
                  pipeline_smoke_only=bool(args.pipeline_smoke_only), numbers_meaningless=bool(args.pipeline_smoke_only),
                  allow_partial=bool(args.allow_partial), readout_amendment=amendment,
                  aggregation=f"scene macro; paired common scenes; paired scene bootstrap {args.bootstrap_replicates} draws seed {args.bootstrap_seed}",
                  coverage=dict(states=len(rows), scenes=len({r["scene"] for r in rows}), episodes=len(episodes), observed_states=sum(r["observed"] for r in rows),
                                positive_states=sum(r["observed"] and r["positive"] for r in rows), point_cache_states=sum(r["point_cache_available"] for r in rows),
                                natural_decisions=sum(a["natural_decisions"] for a in audits), sensor_frames=sum(a["sensor_frames"] for a in audits),
                                min_depth_alignment=min(a["min_depth_alignment"] for a in audits), missing_slots=len(missing),
                                unknown_states=sum(r["unknown_label_count"] > 0 for r in rows), allow_partial=bool(args.allow_partial),
                                cache_crosschecked_states=sum(1 for r in rows if r.get("cache_crosscheck"))),
                  navigation=dict(episodes=len(episodes), stop_sr025=avg([e["stop_sr025"] for e in episodes.values()]),
                                  mean_steps=avg([e["steps"] for e in episodes.values()]), mean_decisions=avg([e["decision_count"] for e in episodes.values()])),
                  panels=panels, decision_rules=rules, replay=replay_report, audits=audits,
                  primary_definition=PRIMARY, exploratory=dict(metrics=list(EXPLORATORY), bonferroni=BONFERRONI),
                  evaluator_sha256=sha256_file(Path(__file__)), evaluator_path=str(Path(__file__).resolve()), pinned_code_sha256=pins,
                  checkpoints=dict(gate=None if args.gate_checkpoint is None else dict(path=str(args.gate_checkpoint), sha256=sha256_file(args.gate_checkpoint)),
                                   source=None if args.source_checkpoint is None else dict(path=str(args.source_checkpoint), sha256=sha256_file(args.source_checkpoint))))
    dump(args.out / "results.json", result)
    dump(args.out / "state_metrics.json", rows)
    dump(args.out / "missing_slots.json", missing)
    dump(args.out / "episodes.json", list(episodes.values()))
    (args.out / "REPORT.md").write_text(markdown(result), encoding="utf8")
    brief = {k: v for k, v in result["coverage"].items()}
    brief["bare_observed_target_top1"] = panels["bare/all/observed_target"]["metrics"]["top1"]["baseline"]
    brief["bare_unconditional_osg"] = panels["bare/all/all_slots"]["metrics"]["top1"]["baseline"]
    brief["decision_rules"] = result["decision_rules"]
    brief["pipeline_smoke_only"] = result["pipeline_smoke_only"]
    brief["replay_checks"] = None if replay_report is None else replay_report["checks"]
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
