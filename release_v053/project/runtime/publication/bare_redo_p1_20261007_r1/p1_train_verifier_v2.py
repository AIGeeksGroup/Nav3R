"""build-p1 step 4b: cluster VERIFIER v2 on the streaming M5t09 rows (p1_stream_rows_v2.py), TOP-16 clusters only (= what
the deployed PointProposer scores), label purity30 (goal-instance purity >= 0.3, the strict label of verifier_ft_e2_purity30),
family mlp_hand_ptv3 (the deployed family), 3 seeds (42, 123, 777); per seed the epoch with the best S2-SELECTION AUROC
(train_mlp of r1_train_verifier_v1.py, imported from a BYTE-IDENTICAL copy, sha-checked), best-of-seeds by selection AUROC
(as v1).  Hand-feature normalisation mu/sd from the TRAINING partition (as v1).  fp32 training and fp32 inference (the
deployed verifier runs fp32 on the fp32 cluster-mean of the fp16 cache - the stored cluster features are exactly that).
Output: verifier_mlp_hand_ptv3.pt in the deployed checkpoint format {state, use_pt, mu, sd, hand, tau} + verifier_results.json.
Usage: --rows DIR --out DIR [--seeds 42,123,777]
"""
import argparse, json, sys, collections
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402

ORIG = C.P / 'bare_r2_pointwise_semantics_20260920_r1'


def check_copies():
    for name in ('r1_train_verifier_v1.py', 'r1_calibrate_proposals_v1.py'):
        mine = Path(__file__).resolve().parent / name
        assert C.sha256_file(mine) == C.sha256_file(ORIG / name), f'{name} is not a byte-identical copy of {ORIG / name}'


def load_rows(rows_dir):
    d = Path(rows_dir); dec = {}; eps = {}; cl = []
    for f in sorted(d.glob('decisions_shard*.jsonl')):
        for l in open(f):
            if not l.endswith('\n'): continue
            x = json.loads(l)
            if x.get('episode_done'): eps[x['identity']] = x
            else: dec[x['key']] = x
    for f in sorted(d.glob('clusters_shard*.jsonl')):
        for l in open(f):
            if l.endswith('\n'): cl.append(json.loads(l))
    eps = {k: v for k, v in eps.items() if v.get('ok')}
    cl = [r for r in cl if r['identity'] in eps]
    feats = {}
    for ident in {r['identity'] for r in cl}:
        feats[ident] = np.load(d / 'cfeat' / f'{ident}.npy')
    Xp = np.stack([feats[r['identity']][r['cfeat_row']] for r in cl]).astype(np.float32) if cl else np.zeros((0, 1088), np.float32)
    return dec, eps, cl, Xp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True); ap.add_argument('--seeds', default='42,123,777'); ap.add_argument('--purity', type=float, default=0.3)
    ap.add_argument('--allow-missing-gt', action='store_true', help='tests only')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check_copies()
    from r1_train_verifier_v1 import train_mlp, auroc, prec_at_recall, HAND  # noqa: E402  (byte-identical copy)
    dec, eps, cl, Xp = load_rows(a.rows)
    assert all(r['rank'] < C.P1_FIXED['max_proposals'] for r in cl), 'rows must be top-16 only'
    if not a.allow_missing_gt: assert all('purity_target' in r for r in cl), 'GT purity missing'
    Xh = np.array([r['hand'] for r in cl], np.float32); y = np.array([int(r.get('purity_target', 0.0) >= a.purity) for r in cl]); part = np.array([r['partition'] for r in cl])
    tr = part == 'training'; se = part == 'selection'; co = part == 'confirmation'
    mu = Xh[tr].mean(0); sd = Xh[tr].std(0) + 1e-6; Xn = (Xh - mu) / sd
    print(json.dumps(dict(rows={k: int((part == k).sum()) for k in ('training', 'selection', 'confirmation')}, positives={k: int(y[part == k].sum()) for k in ('training', 'selection', 'confirmation')})), flush=True)
    best = None; per_seed = []
    for seed in [int(s) for s in a.seeds.split(',')]:
        m, au, ep = train_mlp(Xn[tr], Xp[tr], y[tr], Xn[se], Xp[se], y[se], True, seed, device)
        per_seed.append(dict(seed=seed, sel_auroc=au, epoch=ep))
        if best is None or au > best[1]: best = (m, au, seed, ep)
    m = best[0]; m.eval()
    with torch.no_grad():
        s = torch.sigmoid(m(torch.tensor(Xn, dtype=torch.float32, device=device), torch.tensor(Xp, dtype=torch.float32, device=device))).cpu().numpy()
    torch.save(dict(state=m.state_dict(), use_pt=True, mu=mu, sd=sd, hand=HAND, tau=C.P1_FIXED['tau'], label=f'purity>={a.purity}', top_k=C.P1_FIXED['max_proposals'], rows_dir=str(a.rows),
                    seed=best[2], epoch=best[3], sel_auroc=best[1]), out / 'verifier_mlp_hand_ptv3.pt')
    res = dict(args=vars(a), per_seed=per_seed, chosen=dict(seed=best[2], epoch=best[3], sel_auroc=best[1]), readouts={})
    for pn, msk in (('training', tr), ('selection', se), ('confirmation', co)):
        res['readouts'][pn] = dict(auroc=auroc(s[msk], y[msk]), n=int(msk.sum()), pos=int(y[msk].sum()), prec_at_r50=prec_at_recall(s[msk], y[msk], 0.5) if msk.any() else None)
    json.dump(res, open(out / 'verifier_results.json', 'w'), indent=1, default=float); print(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
