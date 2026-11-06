"""verifier v3 identity gate I1 (PREREG_VERIFIER_V3_ZH.md): v3_common.CF on the OFFICIAL rows_m5t09_v2_1 with the deployed v2_1
verifier must reproduce every count of theta_q_e1p1.json (16 cells x selection / confirmation / training_report) exactly, and
done.json n_decisions_record must equal the record's decision_trace length.  Also I3 (fold assignment) is printed.  CPU.
Usage: --out JSON
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_common as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit('refusing to overwrite')
    rows = V.P1PKG / 'runs/rows_m5t09_v2_1'; ref = json.load(open(V.P1PKG / 'runs/verifier_v2_1_purity30/theta_q_e1p1.json'))
    dec, eps, cl, Xp = V.load_rows(rows); oc = V.load_outcomes(); platt = V.load_platt()
    assert abs(platt[0] - ref['provenance']['platt']['a']) < 1e-15 and abs(platt[1] - ref['provenance']['platt']['b']) < 1e-15
    sys.path.insert(0, str(V.PUB / 'bare_depthspin_rerun_20261006_r1')); import p1_proposals as PP
    sys.path.insert(0, str(V.P1PKG)); import p1v2_common as C
    recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    bad_n = [i[:12] for i, e in eps.items() if int(e['n_decisions_record']) != len(recs[i]['decision_trace'])]
    v = torch.load(V.P1PKG / 'runs/verifier_v2_1_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
    m = PP.VerifierMLP(PP.HAND_DIM, True); m.load_state_dict(v['state']); m.eval()
    with torch.no_grad():
        q = torch.sigmoid(m(torch.tensor((np.array([r['hand'] for r in cl], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)), torch.tensor(Xp))).numpy().astype(np.float64)
    cf = V.CF(dec, eps, cl, oc, platt); T = cf.table(q)
    keys = ('covered', 'failures', 'successes', 'rescued', 'broken', 'triggered', 'first_trigger_correct', 'vetoed_p_raw', 'persistence_pending', 'inert_index_lt4', 'net')
    diffs = []; n_cmp = 0
    for cell in V.CELLS:
        g = ref['grid'][f'{cell[0]}|{cell[1]}']
        for pn, rk in (('selection', 'selection'), ('confirmation', 'confirmation'), ('training', 'training_report')):
            mine = V.summarize(T, cell, [i for i in cf.covered if eps[i]['partition'] == pn], cf)
            for k in keys:
                n_cmp += 1
                if mine[k] != g[rk][k]: diffs.append(dict(cell=cell, part=pn, key=k, mine=mine[k], ref=g[rk][k]))
    folds = V.scene_folds(eps)
    res = dict(I1_identical=(not diffs and not bad_n), n_compared=n_cmp, diffs=diffs[:50], n_diffs=len(diffs), n_decisions_record_mismatch=bad_n,
               covered=len(cf.covered), folds=dict(episodes={k: sum(1 for i, e in eps.items() if folds[e['scene']] == k) for k in range(V.N_FOLDS)},
                                                   scenes={k: sum(1 for s, f in folds.items() if f == k) for k in range(V.N_FOLDS)}))
    json.dump(res, open(a.out, 'w'), indent=1, default=str); print(json.dumps(res, default=str))


if __name__ == '__main__':
    main()
