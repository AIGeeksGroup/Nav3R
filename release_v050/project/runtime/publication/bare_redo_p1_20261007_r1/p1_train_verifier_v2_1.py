"""build-p1 step 4b v2_1 (= p1_train_verifier_v2.py + review-redo RISK-2: rows ONLY through p1v2_1_rows.load_rows, which
accepts only atomically published episodes whose every row / cfeat belongs to the run_id in done.json; legacy v2 shard
files are refused).  Training recipe unchanged: cluster VERIFIER on the streaming M5t09 rows, TOP-16 clusters only, label
purity30, family mlp_hand_ptv3, seeds 42/123/777, per seed the best S2-SELECTION-AUROC epoch (train_mlp of a byte-identical
r1_train_verifier_v1.py copy), best-of-seeds by selection AUROC; mu/sd from the TRAINING partition; fp32 train + inference.
Output: verifier_mlp_hand_ptv3.pt (deployed format {state, use_pt, mu, sd, hand, tau}) + verifier_results.json.
Usage: --rows DIR --out DIR [--seeds 42,123,777]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402

ORIG = C.P / 'bare_r2_pointwise_semantics_20260920_r1'


def check_copies():
    for name in ('r1_train_verifier_v1.py', 'r1_calibrate_proposals_v1.py'):
        mine = Path(__file__).resolve().parent / name
        assert C.sha256_file(mine) == C.sha256_file(ORIG / name), f'{name} is not a byte-identical copy of {ORIG / name}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True); ap.add_argument('--seeds', default='42,123,777'); ap.add_argument('--purity', type=float, default=0.3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check_copies()
    from r1_train_verifier_v1 import train_mlp, auroc, prec_at_recall, HAND  # noqa: E402  (byte-identical copy)
    dec, eps, cl, Xp = RW.load_rows(a.rows)
    assert all(r['rank'] < C.P1_FIXED['max_proposals'] for r in cl), 'rows must be top-16 only'
    assert all('purity_target' in r for r in cl), 'GT purity missing'
    stub = sorted({bool(e.get('label_stub')) for e in eps.values()})
    Xh = np.array([r['hand'] for r in cl], np.float32); y = np.array([int(r['purity_target'] >= a.purity) for r in cl]); part = np.array([r['partition'] for r in cl])
    tr = part == 'training'; se = part == 'selection'; co = part == 'confirmation'
    mu = Xh[tr].mean(0); sd = Xh[tr].std(0) + 1e-6; Xn = (Xh - mu) / sd
    print(json.dumps(dict(episodes=len(eps), label_stub=stub, rows={k: int((part == k).sum()) for k in ('training', 'selection', 'confirmation')}, positives={k: int(y[part == k].sum()) for k in ('training', 'selection', 'confirmation')})), flush=True)
    best = None; per_seed = []
    for seed in [int(s) for s in a.seeds.split(',')]:
        m, au, ep = train_mlp(Xn[tr], Xp[tr], y[tr], Xn[se], Xp[se], y[se], True, seed, device)
        per_seed.append(dict(seed=seed, sel_auroc=au, epoch=ep))
        if best is None or au > best[1]: best = (m, au, seed, ep)
    m = best[0]; m.eval()
    with torch.no_grad():
        s = torch.sigmoid(m(torch.tensor(Xn, dtype=torch.float32, device=device), torch.tensor(Xp, dtype=torch.float32, device=device))).cpu().numpy()
    run_ids = sorted({e['run_id'] for e in eps.values()})
    torch.save(dict(state=m.state_dict(), use_pt=True, mu=mu, sd=sd, hand=HAND, tau=C.P1_FIXED['tau'], label=f'purity>={a.purity}', top_k=C.P1_FIXED['max_proposals'], rows_dir=str(Path(a.rows).resolve()),
                    rows_run_ids=run_ids, label_stub=stub, seed=best[2], epoch=best[3], sel_auroc=best[1]), out / 'verifier_mlp_hand_ptv3.pt')
    res = dict(args=vars(a), episodes=len(eps), rows_run_ids=run_ids, label_stub=stub, per_seed=per_seed, chosen=dict(seed=best[2], epoch=best[3], sel_auroc=best[1]), readouts={},
               script_sha256=C.sha256_file(Path(__file__).resolve()), rows_module_sha256=C.sha256_file(Path(RW.__file__).resolve()))
    for pn, msk in (('training', tr), ('selection', se), ('confirmation', co)):
        res['readouts'][pn] = dict(auroc=auroc(s[msk], y[msk]), n=int(msk.sum()), pos=int(y[msk].sum()), prec_at_r50=prec_at_recall(s[msk], y[msk], 0.5) if msk.any() else None)
    json.dump(res, open(out / 'verifier_results.json', 'w'), indent=1, default=float); print(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
