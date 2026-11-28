"""verifier v3 integrity check I2 (PREREG_VERIFIER_V3_ZH.md section 12): rows_v3 covers 600/600 ok episodes (M0 sha asserted in
the stream), every cluster carries the v3 extras incl. the GT 'lab' block, every decision with a cloud carries v3d; agreement with
the official rows_m5t09_v2_1 (report only: PTv3 encode is nondeterministic): equal cluster count per decision, and for decisions with
equal counts the per-rank purity30 agreement / |d mean_p| / |d n|.  CPU.  Usage: --rows DIR --out JSON
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_common as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit('refusing to overwrite')
    d1, e1, c1, _ = V.load_rows(a.rows); d0, e0, c0, _ = V.load_rows(V.P1PKG / 'runs/rows_m5t09_v2_1')
    miss_v3 = sum(1 for r in c1 if 'v3' not in r or 'lab' not in r['v3']); miss_v3d = sum(1 for d in d1.values() if d.get('has_cloud') and 'v3d' not in d)
    g1 = collections.defaultdict(list); g0 = collections.defaultdict(list)
    for r in c1: g1[r['key']].append(r)
    for r in c0: g0[r['key']].append(r)
    keys = sorted(set(d1) & set(d0)); eq = 0; n_cmp = 0; agree = 0; dmp = []; dn = []; tp = []
    for k in keys:
        a1 = g1.get(k, []); a0 = g0.get(k, [])
        if len(a1) == len(a0):
            eq += 1
            for x, y in zip(a0, a1):
                n_cmp += 1; agree += int((x['purity_target'] >= 0.3) == (y['purity_target'] >= 0.3)); dmp.append(abs(x['mean_p'] - y['mean_p'])); dn.append(abs(x['n'] - y['n']))
        tp.append((d0[k].get('target_pts'), d1[k].get('target_pts')))
    tpa = np.array([(x, y) for x, y in tp if x is not None and y is not None], float)
    res = dict(episodes=len(e1), ok_episodes=sum(1 for e in e1.values() if e.get('ok')), same_identities=(set(e1) == set(e0)), decisions=len(d1), decisions_official=len(d0),
               clusters=len(c1), clusters_official=len(c0), missing_v3_or_lab=miss_v3, missing_v3d=miss_v3d, decisions_equal_cluster_count=eq / max(len(keys), 1),
               rank_pairs=n_cmp, purity30_agreement=agree / max(n_cmp, 1), mean_abs_d_mean_p=float(np.mean(dmp)) if dmp else None, mean_abs_d_n=float(np.mean(dn)) if dn else None,
               target_pts_corr=float(np.corrcoef(tpa[:, 0], tpa[:, 1])[0, 1]) if len(tpa) > 2 else None,
               pos30=sum(r['purity_target'] >= 0.3 for r in c1), pos30_official=sum(r['purity_target'] >= 0.3 for r in c0), pos_sing50=sum(r['v3']['lab']['sing_share'] > 0.5 for r in c1 if 'lab' in r.get('v3', {})))
    res['I2_pass'] = bool(res['episodes'] == 600 and res['ok_episodes'] == 600 and res['same_identities'] and miss_v3 == 0 and miss_v3d == 0)
    json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(res))


if __name__ == '__main__':
    main()
