"""P1 insertion statistics per arm on the selection1000 identities, read-only.
For each identity the completed record is taken from the first records file in sorted order (same rule as paper_nav_tables_v1.py);
decisions/insertions are counted from actual_execution_audit.jsonl in the SAME chunk directory, deduplicated by decision_index (last row wins).
Reports decisions, insertions, episodes with >=1 insertion, and SR@0.10 of those episodes for the arm and for E1 on the same identities.
Usage: insertion_stats_v1.py OUT_JSON --selection SEL --arm NAME=RUNGLOB[,RUNGLOB...] ... (RUNGLOB matches chunk directories)"""
import argparse, glob, json, os
from pathlib import Path


def load(run_globs, sel):
    rec, src = {}, {}
    for pat in run_globs:
        for f in sorted(glob.glob(os.path.join(pat, 'rollout', 'records_*.jsonl'))):
            for l in open(f):
                if not (l.strip() and l.endswith('\n')): continue
                r = json.loads(l)
                i = r['identity_sha256']
                if r.get('status') != 'complete' or i in rec or i not in sel: continue
                d = float(r['final_dtg_m'])
                rec[i] = float(bool(r.get('stop_called')) and d < 0.10)
                src[i] = os.path.dirname(os.path.dirname(f))
    return rec, src


def audit(src):
    by_dir = {}
    for i, d in src.items(): by_dir.setdefault(d, set()).add(i)
    dec, dup = {}, 0
    for d, ids in by_dir.items():
        f = os.path.join(d, 'actual_execution_audit.jsonl')
        if not os.path.exists(f): continue
        for l in open(f):
            if not (l.strip() and l.endswith('\n')): continue
            r = json.loads(l)
            i = r['identity_sha256']
            if i not in ids: continue
            k = (i, int(r['decision_index']))
            dup += k in dec
            dec[k] = bool(r.get('p1_proposal_inserted'))
    return dec, dup


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--selection', required=True)
    ap.add_argument('--arm', action='append', default=[]); a = ap.parse_args()
    sel = {e['identity_sha256'] for e in json.loads(Path(a.selection).read_text())['episodes']}
    arms = {}
    for spec in a.arm:
        name, globs = spec.split('=', 1); arms[name] = load(globs.split(','), sel)
    e1 = arms['E1'][0]
    out = {}
    for name, (rec, src) in arms.items():
        dec, dup = audit(src)
        ins = {}
        for (i, _), v in dec.items(): ins[i] = ins.get(i, 0) + int(v)
        eps = sorted(i for i, v in ins.items() if v)
        out[name] = dict(n_records=len(rec), n_with_audit=len({i for i, _ in dec}), decisions=len(dec), duplicate_audit_rows=dup,
                         insertions=sum(ins.values()), episodes_with_insertion=len(eps),
                         sr010_arm_on_inserted=(sum(rec[i] for i in eps) / len(eps)) if eps else None,
                         sr010_e1_on_inserted=(sum(e1[i] for i in eps) / len(eps)) if eps else None,
                         inserted_success_arm=int(sum(rec[i] for i in eps)), inserted_success_e1=int(sum(e1[i] for i in eps)))
        print(name, json.dumps(out[name]))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
