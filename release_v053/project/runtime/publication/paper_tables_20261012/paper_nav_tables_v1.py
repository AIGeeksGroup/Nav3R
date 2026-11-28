"""Paper navigation tables (Tables III/IV style), read-only on closed-loop records.
Each ARM is NAME=GLOB[,GLOB...] (records_*.jsonl globs); duplicates of an identity keep the first file in sorted order.
Metrics per episode: SR@0.10 (STOP & DTG<0.10), SPL@0.10 (spl_010m), SR@0.25 (STOP & DTG<=0.25), SPL@0.25 (spl_025m),
Prox@0.25 (DTG<=0.25, no STOP), SoftSPL, DTG (m), collisions/actions; plus point-update admission counts.
Pairs: every pair (A, B) given with --pair A:B on the common identities; scene-cluster bootstrap (10000, seed 20261007)
and scene sign-flip (200000).  Usage: paper_nav_tables_v1.py OUT_JSON --arm NAME=GLOB ... --pair A:B ... [--selection SEL]"""
import argparse, collections, glob, json
from pathlib import Path
import numpy as np

METRICS = ('sr010', 'spl010', 'sr025', 'spl025', 'prox025', 'softspl', 'dtg', 'coll_rate')


def load(globs):
    out = {}
    for pat in globs:
        for f in sorted(glob.glob(pat)):
            for l in open(f):
                if not (l.strip() and l.endswith('\n')): continue
                r = json.loads(l)
                if r.get('status') != 'complete' or r['identity_sha256'] in out: continue
                d = float(r['final_dtg_m']); s = bool(r.get('stop_called')); steps = max(int(r['steps']), 1)
                out[r['identity_sha256']] = dict(
                    scene=r['scene_id'], cat=r['object_category'],
                    sr010=float(s and d < 0.10), spl010=float(r.get('spl_010m') or 0.0), sr025=float(s and d <= 0.25), spl025=float(r.get('spl_025m') or 0.0),
                    prox025=float(d <= 0.25), softspl=float(r.get('soft_spl') or 0.0), dtg=d, coll_rate=float(r.get('collisions') or 0) / steps,
                    upd_ok=int(r.get('navigation_successful_point_updates') or 0) + int(r.get('initial_scan_successful_point_updates') or 0),
                    upd_rej=int(r.get('navigation_rejected_point_updates') or 0) + int(r.get('initial_scan_rejected_point_updates') or 0),
                    upd_skip=int(r.get('navigation_skipped_point_updates') or 0), steps=steps)
    return out


def boot(scenes, d, n=10000, seed=20261007):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n): out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [float(np.mean(d)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def flip(scenes, d, n=200000, seed=20261007):
    by = collections.defaultdict(float)
    for s, v in zip(scenes, d): by[s] += v
    s_ = np.asarray(list(by.values())); obs = abs(s_.sum()); rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done); hits += int((np.abs(rng.choice([-1.0, 1.0], size=(m, len(s_))) @ s_) >= obs - 1e-12).sum()); done += m
    return hits / n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--arm', action='append', default=[]); ap.add_argument('--pair', action='append', default=[])
    ap.add_argument('--selection'); a = ap.parse_args()
    out = Path(a.out); assert not out.exists()
    arms = {}
    for spec in a.arm:
        name, gl = spec.split('=', 1); arms[name] = load(gl.split(','))
    sel = None
    if a.selection:
        sel = {e['identity_sha256'] for e in json.loads(Path(a.selection).read_text())['episodes']}
        for k in arms: arms[k] = {i: v for i, v in arms[k].items() if i in sel}
    res = dict(arms={}, pairs={})
    for name, x in arms.items():
        ids = sorted(x)
        res['arms'][name] = dict(n=len(ids), **{m: float(np.mean([x[i][m] for i in ids])) for m in METRICS},
                                 updates=dict(accepted=sum(x[i]['upd_ok'] for i in ids), rejected=sum(x[i]['upd_rej'] for i in ids), skipped=sum(x[i]['upd_skip'] for i in ids)))
    for p in a.pair:
        A, B = p.split(':'); ids = sorted(set(arms[A]) & set(arms[B])); sc = [arms[A][i]['scene'] for i in ids]
        res['pairs'][p] = dict(n=len(ids), **{m: dict(A=float(np.mean([arms[A][i][m] for i in ids])), B=float(np.mean([arms[B][i][m] for i in ids])),
                                                      diff_boot=boot(sc, [arms[A][i][m] - arms[B][i][m] for i in ids]),
                                                      signflip_p=flip(sc, [arms[A][i][m] - arms[B][i][m] for i in ids])) for m in METRICS})
    out.write_text(json.dumps(res, indent=1))
    for name, v in res['arms'].items():
        print(f"{name:10s} n={v['n']:4d} " + ' '.join(f"{m}={v[m]:.4f}" for m in METRICS) + f" upd={v['updates']}")
    for p, v in res['pairs'].items():
        print(f"PAIR {p} n={v['n']}")
        for m in METRICS:
            b = v[m]['diff_boot']; print(f"   {m:9s} A={v[m]['A']:.4f} B={v[m]['B']:.4f} diff={b[0]:+.4f} [{b[1]:+.4f},{b[2]:+.4f}] p={v[m]['signflip_p']:.5f}")


if __name__ == '__main__':
    main()
