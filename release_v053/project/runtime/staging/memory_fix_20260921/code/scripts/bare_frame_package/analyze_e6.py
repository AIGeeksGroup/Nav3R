"""E6 paired-sequential analysis: bare (E1 records) vs nav3r_new on the preregistered identity order.

Looks at the preregistered boundaries (330/660/983 identities in the fixed scene-balanced order).
Primary endpoint: paired StopSR025 delta (nav3r_new - bare), episode-weighted.  Boundary decision:
two-sided cluster-robust (scene) z test against the O'Brien-Fleming-type nominal alphas
0.0005 / 0.014 / 0.045.  CIs: scene-cluster bootstrap of the ratio-of-sums estimator.  Futility is
NON-binding (advisory only): look 1 delta <= -1 pp, look 2 delta <= +1 pp.  STOP_REQUEST semantics:
a look whose boundary is crossed (either direction) is binding and writes STOP_REQUEST, which stops
new dispatch (in-flight chunks finish); a 'continue' decision unlocks the next block of identities.

Before any binding look decision the first-k identities of BOTH arms pass the shared record
provenance / audit-coverage checks (record_checks.py: Nav3R policy, no task adapter, bare v182b
acceptance bound to the provenance adapter, control mode, audit rows == decision_count for every
identity; E1 bare records: mtu3d_baseline, nothing else).  The look JSON carries the audit-row
counts.  STOP_REQUEST is written idempotently and the decision file is written LAST, so a
pre-existing STOP_REQUEST (e.g. a lead pause) can never leave a half-processed look.

Pure-python statistics (no numpy) so the preflight unit tests can exercise every rule.
"""
import argparse, hashlib, json, math, random, time
from collections import defaultdict
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import run_panel as r  # noqa: E402
import record_checks as rc  # noqa: E402

FIELDS = ["StopSR025", "StopSPL025", "DTG", "StopSR010", "StopSPL010", "SoftSPL", "collisions"]
PRIMARY = "StopSR025"
SECONDARY = ["StopSPL025", "DTG"]


def metric(x):
    assert type(x["stop_called"]) is bool
    dtg, initial, path = (float(x[k]) for k in ("final_dtg_m", "initial_dtg_m", "path_length_m"))
    assert all(math.isfinite(v) and v >= 0 for v in (dtg, initial, path))
    s = int(x["stop_called"] and dtg <= .25); s10 = int(x["stop_called"] and dtg <= .10)
    eta = initial / max(initial, path, 1e-8)
    return dict(zip(FIELDS, [s, s * eta, dtg, s10, s10 * eta, float(x["soft_spl"]), float(x["collisions"])]))


def score(rows, keys):
    out = dict(n=len(keys), success=sum(metric(rows[k])[PRIMARY] for k in keys))
    for f in FIELDS: out[f] = sum(metric(rows[k])[f] for k in keys) / max(len(keys), 1)
    return out


def paired_values(treat, control, keys, field):
    """[(scene, d_i)] with d_i = treat_i - control_i for one endpoint."""
    out = []
    for k in keys:
        assert treat[k]["scene_id"] == control[k]["scene_id"], k
        out.append((treat[k]["scene_id"], metric(treat[k])[field] - metric(control[k])[field]))
    return out


def cluster_robust(values):
    """Episode-weighted mean of d_i with a cluster-robust (scene) variance for the ratio-of-sums
    estimator: V = G/(G-1) * sum_g (S_g - delta*n_g)^2 / N^2.  Returns delta, se, z, two-sided p."""
    n = len(values); assert n > 0
    sums = defaultdict(float); counts = defaultdict(int)
    for scene, d in values: sums[scene] += d; counts[scene] += 1
    delta = sum(sums.values()) / n; g = len(sums)
    if g < 2: return dict(delta=delta, se=None, z=None, p=None, clusters=g, n=n)
    v = (g / (g - 1)) * sum((sums[s] - delta * counts[s]) ** 2 for s in sums) / n ** 2
    se = math.sqrt(v)
    if se == 0.0:
        z = 0.0 if delta == 0.0 else math.copysign(float("inf"), delta); p = 1.0 if delta == 0.0 else 0.0
    else:
        z = delta / se; p = math.erfc(abs(z) / math.sqrt(2))
    return dict(delta=delta, se=se, z=z, p=p, clusters=g, n=n)


def scene_bootstrap(values, reps, seed):
    sums = defaultdict(float); counts = defaultdict(int)
    for scene, d in values: sums[scene] += d; counts[scene] += 1
    scenes = sorted(sums); g = len(scenes); rng = random.Random(seed)
    ss = [sums[s] for s in scenes]; cc = [counts[s] for s in scenes]
    samples = []
    for _ in range(reps):
        num = 0.0; den = 0
        for _ in range(g):
            i = rng.randrange(g); num += ss[i]; den += cc[i]
        samples.append(num / den)
    samples.sort()
    return dict(ci95=[samples[int(0.025 * reps)], samples[min(reps - 1, int(0.975 * reps))]], scenes=g, reps=reps, seed=seed)


def decide(look, delta, p, alphas, futility, n_looks):
    """Binding boundary decision + non-binding futility advisory for look index `look` (1-based)."""
    alpha = alphas[look - 1]
    crossed = p is not None and p < alpha
    if crossed:
        decision = "stop_efficacy" if delta > 0 else "stop_harm"
    elif look == n_looks:
        decision = "final_no_boundary"
    else:
        decision = "continue"
    fut = futility.get(str(look))
    advisory = fut is not None and delta <= fut
    return dict(look=look, nominal_alpha=alpha, p=p, boundary_crossed=crossed, decision=decision,
                futility_threshold=fut, futility_advisory_nonbinding=advisory,
                binding=decision.startswith("stop"))


def look_keys(k):
    eps = r.episodes(); order = r.identity_order(); b = r.look_boundaries()[k - 1]
    return [eps[i]["identity_sha256"] for i in order[:b]]


def provenance_checks(keys, treat, control):
    """Record provenance + audit coverage of the first-k identities of both arms (binding looks)."""
    pre = json.loads((r.P / "preregistration.json").read_text())
    assert all(r.sha(p) == h for p, h in pre["code_sha256"].items()), "code changed since preregistration"
    assert all(r.sha(p) == h for p, h in pre["provenance_sha256"].items()), "provenance changed since preregistration"
    treat_summary = rc.check_arm("nav3r_new", r.ARMS["nav3r_new"], treat, keys, r.audit_rows("nav3r_new"), r.PROV)
    control_summary = rc.check_bare_arm(control, keys)
    audit = rc.audit_by_identity(r.audit_rows("nav3r_new"), "nav3r_new", r.ARMS["nav3r_new"])
    return dict(treat=treat_summary, control=control_summary,
                decision_disagreement_from_4=rc.decision_disagreement(audit, keys), passed=True)


def analyze(k, reps, seed, treat_rows=None, control_rows=None, keys=None, checks=True):
    cfg = r.CFG; e6 = cfg["e6"]
    keys = look_keys(k) if keys is None else keys
    treat = r.complete("nav3r_new") if treat_rows is None else treat_rows
    control = r.complete("bare") if control_rows is None else control_rows
    missing = [x for x in keys if x not in treat or x not in control]
    if missing:
        raise SystemExit(json.dumps(dict(look=k, ready=False, required=len(keys), missing=len(missing))))
    out = dict(schema="nav3r-bare-frame-e6-look/v2", look=k, boundary=len(keys), created=time.time(), n=len(keys),
               scenes=len({control[x]["scene_id"] for x in keys}), treat=score(treat, keys), control=score(control, keys),
               identity_order_sha256=hashlib.sha256(json.dumps(r.identity_order()).encode()).hexdigest(), endpoints={},
               record_checks=(provenance_checks(keys, treat, control) if checks else None))
    for f in FIELDS:
        vals = paired_values(treat, control, keys, f)
        out["endpoints"][f] = dict(cluster_robust(vals), bootstrap=scene_bootstrap(vals, reps, seed + FIELDS.index(f)))
    prim = out["endpoints"][PRIMARY]
    out["decision"] = decide(k, prim["delta"], prim["p"], e6["alphas"], e6["futility_delta"], len(r.look_boundaries()))
    out["treat_only_success"] = sum(int(metric(treat[x])[PRIMARY] > metric(control[x])[PRIMARY]) for x in keys)
    out["control_only_success"] = sum(int(metric(treat[x])[PRIMARY] < metric(control[x])[PRIMARY]) for x in keys)
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("--look", type=int); p.add_argument("--interim", action="store_true")
    p.add_argument("--reps", type=int, default=None); p.add_argument("--seed", type=int, default=None); a = p.parse_args()
    e6 = r.CFG["e6"]; reps = a.reps or int(e6["bootstrap_replicates"]); seed = a.seed or int(e6["bootstrap_seed"])
    if a.interim:
        treat = r.complete("nav3r_new"); control = r.complete("bare"); keys = [x for x in look_keys(len(r.look_boundaries())) if x in treat and x in control]
        if not keys: print(json.dumps(dict(interim=True, complete_pairs=0))); return
        res = analyze(len(r.look_boundaries()), min(reps, 10000), seed, treat, control, keys, checks=False)
        res.update(interim_descriptive_only=True, decision=None, note="completion-order subset; not a preregistered look; no decision; no provenance checks")
        print(json.dumps(res, indent=2)); return
    assert a.look is not None and 1 <= a.look <= len(r.look_boundaries())
    prev = r.look_decisions()
    for j in range(1, a.look):
        assert prev.get(j, {}).get("decision") == "continue", f"look {j} must have decided 'continue' before look {a.look}"
    d = P / "looks"; d.mkdir(exist_ok=True)
    assert not (d / f"look{a.look}_decision.json").exists(), "look already decided; never re-analyze a look"
    res = analyze(a.look, reps, seed)  # provenance + audit checks run inside (binding look)
    assert res["record_checks"]["passed"] is True
    (d / f"look{a.look}.json").write_text(json.dumps(res, indent=2))
    dec = dict(res["decision"], look=a.look, created=time.time(), delta=res["endpoints"][PRIMARY]["delta"], n=res["n"],
               record_checks=res["record_checks"])
    if dec["futility_advisory_nonbinding"]:
        (d / f"FUTILITY_ADVISORY_look{a.look}.json").write_text(json.dumps(dec, indent=2))
    if dec["binding"]:
        # idempotent: a STOP_REQUEST written earlier (lead pause) is appended to, never a crash
        with (P / "STOP_REQUEST").open("a") as f: f.write(json.dumps(dict(reason=dec["decision"], look=a.look, created=time.time())) + "\n")
    # the decision file is written LAST: its existence means every side effect above is complete
    (d / f"look{a.look}_decision.json").write_text(json.dumps(dec, indent=2))
    print(json.dumps(dict(look=a.look, n=res["n"], primary=res["endpoints"][PRIMARY], decision=dec), indent=2))


if __name__ == "__main__": main()
