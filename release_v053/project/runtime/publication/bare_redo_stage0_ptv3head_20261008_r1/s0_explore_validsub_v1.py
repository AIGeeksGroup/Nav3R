"""Stage 0 EXPLORATORY (not preregistered; written after the preregistered verdict): does the point-aware head help on
the confirmation rows where the goal candidate actually HAS point evidence in the M0 map?  Subgroups of the strict
confirmation rows: (V) >= 1 strict-positive candidate with ptv3_valid, (N) none.  Median heads only (Q s777, P sonata s777,
P s1 s777) + 3-seed means; paired scene bootstrap as in s0_eval_v1 (same draws).  Descriptive only; cannot change the verdict.
Usage: python s0_explore_validsub_v1.py --out results/stage0_explore_validsub_v1.json
"""
import sys
sys.dont_write_bytecode = True
import argparse, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s0_eval_v1 as EV  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); t0 = time.time()
    if Path(a.out).exists(): raise SystemExit('refusing to overwrite')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); E = EV.Evaluator(EV.PKG / 'trainer_inputs', dev)
    sc = {}
    for s in EV.SEEDS:
        sc[f'Q_s{s}'] = E.score(EV.HEAD / f'runs_strict/s_q_mlp_s{s}/best_head.pt', 'sonata')[0]
        for enc in ('sonata', 's1'):
            sc[f'P_{enc}_s{s}'] = E.score(EV.PKG / f'runs/p_{enc}_s{s}/best_head.pt', enc)[0]
    pk = E.pack('sonata')
    vflag = {}; pos_valid = []; neg_valid = []
    for b, (pt, pv) in zip(E.base, pk):
        if b['partition'] != 'confirmation': continue
        real = b['real'].cpu().numpy(); v = pv.cpu().numpy(); ridx = np.nonzero(real)[0]
        pos = [i for i in ridx if i in b['pos']]; neg = [i for i in ridx if i not in b['pos']]
        pos_valid += [bool(v[i]) for i in pos]; neg_valid += [bool(v[i]) for i in neg]
        if b['pos']: vflag[b['row']] = any(v[i] for i in pos)
    conf = [r for r in sc['Q_s777'] if r['partition'] == 'confirmation']; boot = EV.Boot(conf)
    res = dict(note='EXPLORATORY, post hoc; not part of the preregistered verdict', valid_rate_strict_positive_cands=float(np.mean(pos_valid)), valid_rate_other_real_cands=float(np.mean(neg_valid)),
               strict_rows=len(vflag), rows_with_valid_positive=int(sum(vflag.values())), subgroups={})
    for name, keep in (('V_positive_has_points', True), ('N_positive_no_points', False)):
        def sub(recs):
            return [r for r in recs if r['partition'] != 'confirmation' or (r['has_pos'] and vflag[r['row']] == keep) or not r['has_pos']]
        g = {}
        for enc in ('sonata', 's1'):
            A = sub(sc[f'P_{enc}_s777']); B = sub(sc['Q_s777'])
            g[f'{enc}_median'] = EV.paired_pick(boot, A, B)
            g[f'{enc}_median']['P'] = EV.m1(A, 'confirmation')['pick_correct']; g[f'{enc}_median']['Q'] = EV.m1(B, 'confirmation')['pick_correct']
            g[f'{enc}_3seed'] = EV.paired_pick(boot, [sub(sc[f'P_{enc}_s{s}']) for s in EV.SEEDS], [sub(sc[f'Q_s{s}']) for s in EV.SEEDS])
        res['subgroups'][name] = g
    res['seconds'] = time.time() - t0; res['script_sha256'] = EV.sha256_file(Path(__file__).resolve())
    Path(a.out).write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
