"""Measure the cross-process run-to-run noise of the bare MTU3D policy (E5 exact-bare tolerance basis).

The E5 SECONDARY exact-bare gate compares writeoff_new / ptv3_zero_new StopSR025 against the E1 bare
records, which were produced by a different process/policy path.  Its tolerance must be
preregistered from measured evidence, not defaulted.  This script measures, on the identities of a
selection (default: the package's own selection66.json), the disagreement between E1 bare records
and the PRIOR bare rollouts named in E1's preregistration (bare66 and the 445 direct-vs-bare pairs):

  * per-identity StopSR025 agreement rate, discordant identities (E1-only / prior-only success),
  * |StopSR025(E1) - StopSR025(prior)| in pp on the overlap (and on the selection subset),
  * DTG / StopSPL025 deltas, and a scene-cluster bootstrap CI of the paired StopSR025 delta.

It writes nothing (prints JSON) unless --output is given.  The lead chooses the tolerance from the
printed numbers and passes it to make_bare_frame_nav_package.py --exact-bare-tolerance-pp with
--exact-bare-tolerance-basis quoting this measurement.  No numbers are chosen here.

usage (package dir): python measure_bare_noise_floor.py [--selection selection66.json] [--output noise_floor.json]
"""
import argparse, json, time
from pathlib import Path
import sys

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import run_panel as r  # noqa: E402
from analyze_e6 import PRIMARY, cluster_robust, metric, paired_values, scene_bootstrap, score  # noqa: E402

PRIOR_BARE = [("physbench_objectnav_bare_mtu3d66_20260915_r1", "runs/*/rollout/records_*.jsonl"),
              ("physbench_objectnav_direct_vs_bare_scene_priority917_20260915_r1", "jobs/pair*/bare/rollout/records_*.jsonl")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selection", type=Path, default=P / r.CFG["selection_file"])
    ap.add_argument("--reps", type=int, default=100000); ap.add_argument("--seed", type=int, default=20260918); ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    eps = json.loads(a.selection.read_text())["episodes"]; selected = {e["identity_sha256"] for e in eps}
    e1 = r.complete("bare")  # E1 records restricted to the package selection
    e1_all = r.read_records(r.ARMS["bare"]["source"]["records_root"], r.ARMS["bare"]["source"]["records_glob"], None, strict=False)
    prior = {}; sources = []
    for name, glob in PRIOR_BARE:
        root = r.R / "publication" / name
        rows = r.read_records(root, glob, None, strict=False)
        for k, x in rows.items():
            if x.get("policy") == "mtu3d_baseline" and x.get("shared_task_adapter") is None and x.get("point_adapter_kind") is None:
                prior.setdefault(k, x)
        sources.append(dict(root=str(root), glob=glob, records=len(rows)))
    out = dict(schema="nav3r-bare-frame-noise-floor/v1", created=time.time(), e1_root=r.ARMS["bare"]["source"]["records_root"], prior_sources=sources,
               e1_complete=len(e1_all), prior_complete=len(prior), selection=str(a.selection), selection_size=len(selected), subsets={})
    for label, e1_rows in (("overlap_all", e1_all), ("selection", e1)):
        common = sorted(k for k in e1_rows if k in prior and (label == "overlap_all" or k in selected))
        if not common: out["subsets"][label] = dict(n=0); continue
        s1 = score(e1_rows, common); s0 = score(prior, common)
        agree = sum(int(metric(e1_rows[k])[PRIMARY] == metric(prior[k])[PRIMARY]) for k in common)
        vals = paired_values(e1_rows, prior, common, PRIMARY)
        out["subsets"][label] = dict(n=len(common), scenes=len({e1_rows[k]["scene_id"] for k in common}),
            e1=s1, prior=s0, stopsr025_delta_pp=100 * (s1[PRIMARY] - s0[PRIMARY]), abs_stopsr025_delta_pp=abs(100 * (s1[PRIMARY] - s0[PRIMARY])),
            per_identity_agreement=agree, per_identity_agreement_rate=agree / len(common),
            e1_only_success=sum(int(metric(e1_rows[k])[PRIMARY] > metric(prior[k])[PRIMARY]) for k in common),
            prior_only_success=sum(int(metric(e1_rows[k])[PRIMARY] < metric(prior[k])[PRIMARY]) for k in common),
            dtg_delta_m=s1["DTG"] - s0["DTG"], stopspl025_delta=s1["StopSPL025"] - s0["StopSPL025"],
            cluster_robust=cluster_robust(vals), bootstrap_stopsr025=scene_bootstrap(vals, a.reps, a.seed) if len(common) >= 10 else None)
    out["note"] = ("measured cross-process noise of the SAME bare configuration; the E5 secondary tolerance is a lead decision "
                   "informed by these numbers (E1 preregistration sanity rule on the 511 overlap: 3.0 pp)")
    text = json.dumps(out, indent=2)
    if a.output:
        with a.output.open("x") as f: f.write(text)
    print(text)


if __name__ == "__main__": main()
