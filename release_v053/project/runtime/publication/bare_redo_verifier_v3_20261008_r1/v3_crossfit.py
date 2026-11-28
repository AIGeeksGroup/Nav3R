"""verifier v3 (build-ver3, 2026-10-08) step 2: train-only cross-fitted comparison of the current verifier recipe (B0 = v2_1
mlp_hand_ptv3 / purity30) and verifier v3 (PRIMARY V3G = HistGradientBoosting on feature groups A-G / purity30) under
PREREG_VERIFIER_V3_ZH.md.  Every arm gets an out-of-fold q for every cluster of all 600 train episodes (5 S2 scene folds; per
outer fold an ensemble over the 4 inner rotations [train 3 folds, early-stop on 1] x seeds), then the E1+P1 first-order
counterfactual (v3_common.CF = p1_theta_q_e1p1_v1 semantics) on the theta_q x persist grid:
  plain  = cell chosen on all 600 OOF episodes (floor 0.90, max net, ties -> higher theta, then persist 2; NONE = no insertion)
  nested = per outer fold, the cell chosen on the other 4 folds is applied to the fold (honest estimate; GATE statistic)
Gate: G1 nested net(V3G) - net(B0) >= +6; G2 paired scene-cluster bootstrap 95% CI lower bound > 0; G3 nested first-trigger
precision(V3G) >= 0.90.  Then the final V3G is refit on all 600 (5 rotations) with the plain cell.  CPU only.
Usage: --rows DIR --out DIR --prereg MD --prereg-sha256 HEX [--common-dir DIR] [--outcomes JSON] [--calibration JSON] [--no-final]
"""
import argparse, collections, json, math, os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_common as V  # noqa: E402

HGB_KW = dict(loss='log_loss', learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=0)
MLP_SEEDS = [42, 123, 777]


def sha256(p):
    import hashlib
    h = hashlib.sha256(); h.update(open(p, 'rb').read()); return h.hexdigest()


def hgb_member(X, y, tr, es, te):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    clf = HGB(**HGB_KW).fit(X[tr], y[tr])
    aus = [V.auroc(p[:, 1], y[es]) or 0.0 for p in clf.staged_predict_proba(X[es])]
    it = int(np.argmax(aus)) + 1
    clf2 = HGB(**dict(HGB_KW, max_iter=it)).fit(X[tr], y[tr])
    assert abs(V.auroc(clf2.predict_proba(X[es])[:, 1], y[es]) - aus[it - 1]) < 1e-9, 'refit with best_iter is not the staged model'
    return dict(pred=[clf2.predict_proba(X[te])[:, 1]], info=dict(best_iter=it, es_auroc=aus[it - 1]), model=clf2)


def mlp_member(Xh, Xp, y, tr, es, te, train_mlp, zero_pt=True):
    mu = Xh[tr].mean(0); sd = Xh[tr].std(0) + 1e-6; Z = ((Xh - mu) / sd).astype(np.float32); dev = torch.device('cpu')
    preds, predz, info = [], [], []
    for seed in MLP_SEEDS:
        m, au, ep = train_mlp(Z[tr], Xp[tr], y[tr], Z[es], Xp[es], y[es], True, seed, dev); m.eval()
        with torch.no_grad():
            xt = torch.tensor(Z[te]); pt = torch.tensor(Xp[te])
            preds.append(torch.sigmoid(m(xt, pt)).numpy().astype(np.float64))
            if zero_pt: predz.append(torch.sigmoid(m(xt, torch.zeros_like(pt))).numpy().astype(np.float64))
        info.append(dict(seed=seed, es_auroc=au, epoch=ep))
    return dict(pred=preds, predz=predz, info=info)


def crossfit(member_fn, fold_row, n):
    q = np.full(n, np.nan); qz = np.full(n, np.nan); infos = []
    for k in range(V.N_FOLDS):
        te = fold_row == k; pool = [f for f in range(V.N_FOLDS) if f != k]; P = []; PZ = []
        for es_f in pool:
            tr = np.isin(fold_row, [f for f in pool if f != es_f]); es = fold_row == es_f
            r = member_fn(tr, es, te); P += r['pred']; PZ += r.get('predz', []); infos.append(dict(outer=k, es_fold=es_f, info=r['info']))
        q[te] = np.mean(P, 0)
        if PZ: qz[te] = np.mean(PZ, 0)
    assert np.isfinite(q).all()
    return q, (qz if np.isfinite(qz).all() else None), infos


def cluster_metrics(q, y, meta, qz=None, ys50=None):
    idx4 = meta['decision'] >= V.MIN_IDX
    out = dict(auroc_all=V.auroc(q, y), auroc_idx4=V.auroc(q[idx4], y[idx4]), prec_at_r50=V.prec_at_recall(q, y, 0.5), prec_at_r80=V.prec_at_recall(q, y, 0.8),
               prec_at_r50_idx4=V.prec_at_recall(q[idx4], y[idx4], 0.5), prec_at_r80_idx4=V.prec_at_recall(q[idx4], y[idx4], 0.8), n=int(len(q)), pos=int(y.sum()))
    out['auroc_by_cat'] = {c: V.auroc(q[meta['goal'] == c], y[meta['goal'] == c]) for c in V.GOAL_CATS}
    if qz is not None: out['auroc_all_pt_zeroed'] = V.auroc(qz, y)
    if ys50 is not None: out['auroc_all_vs_sing50'] = V.auroc(q, ys50)
    # size-prior diagnostic: median q of pure / impure clusters by size band (decision index >= 4)
    sz = {}
    for nm, lo, hi in (('n<500', 0, 500), ('500-2000', 500, 2000), ('>=2000', 2000, 10 ** 9)):
        m = idx4 & (meta['n'] >= lo) & (meta['n'] < hi)
        sz[nm] = dict(pure_n=int((m & (y == 1)).sum()), pure_q_med=float(np.median(q[m & (y == 1)])) if (m & (y == 1)).any() else None,
                      impure_n=int((m & (y == 0)).sum()), impure_q_med=float(np.median(q[m & (y == 0)])) if (m & (y == 0)).any() else None)
    out['q_median_by_size_idx4'] = sz
    # decision level (index >= 4): top-1 pure rate where a pure cluster exists; max-q >= 0.6 where none exists
    by = collections.defaultdict(list)
    for i in np.nonzero(idx4)[0]: by[meta['key'][i]].append(i)
    t1 = [y[max(ix, key=lambda j: (q[j], -j))] for ix in by.values() if y[ix].any()]
    fa = [max(q[ix]) >= 0.6 for ix in by.values() if not y[ix].any()]
    out['decision_top1_pure_rate'] = float(np.mean(t1)) if t1 else None; out['decision_false_alarm_q06'] = float(np.mean(fa)) if fa else None
    out['n_decisions_with_pure'] = len(t1); out['n_decisions_without_pure'] = len(fa)
    return out


def episode_eval(cf, T, fold_ep, ep_goal, sing=None):
    covered = cf.covered; res = {}
    plain = V.choose(T, covered)
    res['plain_cell'] = list(plain); res['plain_all'] = V.summarize(T, plain, covered, cf)
    res['plain_by_foldgroup'] = {g: V.summarize(T, plain, [i for i in covered if fold_ep[i] in fs], cf) for g, fs in (('sel_f0', (0,)), ('conf_f1', (1,)), ('train_f2-4', (2, 3, 4)))}
    res['grid_all'] = {f'{c[0]}|{c[1]}': V.summarize(T, c, covered) for c in V.CELLS}
    nested_cells = {}; contrib = {}; firsts = {}
    for k in range(V.N_FOLDS):
        c = V.choose(T, [i for i in covered if fold_ep[i] != k]); nested_cells[k] = list(c)
        for i in covered:
            if fold_ep[i] == k:
                contrib[i] = V.contrib(T, c, i); firsts[i] = None if c == V.NONE_CELL else T[c]['rows'][i]
    tr = sum(1 for i in covered if firsts[i] and firsts[i][0]); okc = sum(1 for i in covered if firsts[i] and firsts[i][1])
    re = sum(1 for i in covered if firsts[i] and firsts[i][2]); br = sum(1 for i in covered if firsts[i] and firsts[i][3])
    res['nested_cells'] = nested_cells
    res['nested_all'] = dict(covered=len(covered), triggered=tr, first_trigger_correct=okc, rescued=re, broken=br, net=re - br, first_trigger_precision=(okc / tr if tr else None))
    if sing is not None:
        s_ok = sum(1 for i in covered if firsts[i] and firsts[i][0] and sing[firsts[i][5]]); res['nested_all']['first_trigger_sing50_precision'] = (s_ok / tr if tr else None)
        pt = [T[plain]['rows'][i] for i in covered] if plain != V.NONE_CELL else []
        ptr = sum(r[0] for r in pt); res['plain_all']['first_trigger_sing50_precision'] = (sum(1 for r in pt if r[0] and sing[r[5]]) / ptr if ptr else None)
    bycat = {}
    for c in V.GOAL_CATS:
        ids = [i for i in covered if ep_goal[i] == c]
        bycat[c] = dict(episodes=len(ids), failures=sum(not cf.succ[i] for i in ids), nested_rescued=sum(1 for i in ids if firsts[i] and firsts[i][2]), nested_broken=sum(1 for i in ids if firsts[i] and firsts[i][3]),
                        nested_triggered=sum(1 for i in ids if firsts[i] and firsts[i][0]), nested_trigger_correct=sum(1 for i in ids if firsts[i] and firsts[i][1]),
                        plain=V.summarize(T, plain, ids))
        bycat[c]['nested_net'] = bycat[c]['nested_rescued'] - bycat[c]['nested_broken']
    res['by_category'] = bycat
    # selection stability of the plain choice (scene bootstrap, 2000 resamples, re-selection on each resample)
    scenes = sorted({cf.scene[i] for i in covered}); si = {s: j for j, s in enumerate(scenes)}
    cells = V.CELLS; A = np.zeros((len(cells), len(scenes), 3))
    for ci, c in enumerate(cells):
        for i in covered:
            r = T[c]['rows'][i]; A[ci, si[cf.scene[i]]] += (r[0], r[1], r[2] - r[3])
    rng = np.random.default_rng(V.BOOT_SEED); cnt = collections.Counter()
    for _ in range(2000):
        w = np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes)).astype(float); S = np.einsum('csk,s->ck', A, w)
        best = (0, math.inf, math.inf); cell = V.NONE_CELL
        for ci, c in enumerate(cells):
            trg, okk, net = S[ci]
            if trg == 0 or okk / trg < V.PREC_FLOOR: continue
            key = (net, c[0], c[1])
            if key > best: best = key; cell = c
        cnt[f'{cell[0]}|{cell[1]}'] += 1
    res['plain_choice_bootstrap_freq'] = {k: v / 2000 for k, v in cnt.most_common()}
    return res, contrib, firsts


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--out', required=True); ap.add_argument('--prereg', required=True); ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--common-dir', default=str(V.P1PKG)); ap.add_argument('--outcomes', default=str(V.OUTCOMES)); ap.add_argument('--calibration', default=str(V.CALIB)); ap.add_argument('--no-final', action='store_true')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--smoke-shuffle-labels', action='store_true', help='CODE-PATH SMOKE ONLY: training labels permuted (seed 0); results are meaningless by construction')
    a = ap.parse_args(); out = Path(a.out); t0 = time.time()
    if (out / 'results.json').exists(): raise SystemExit(f'refusing to overwrite {out}/results.json')
    if a.smoke_shuffle_labels: assert 'smoke' in out.name, '--smoke-shuffle-labels only into a *smoke* output dir'
    elif sha256(a.prereg) != a.prereg_sha256: raise SystemExit('prereg file changed after its sha was recorded')
    out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(a.threads)
    sys.path.insert(0, a.common_dir)
    from r1_train_verifier_v1 import train_mlp  # noqa: E402  (byte-identical copy of the original verifier trainer)
    dec, eps, cl, Xp = V.load_rows(a.rows, a.common_dir); oc = V.load_outcomes(a.outcomes); platt = V.load_platt(a.calibration)
    fold_scene = V.scene_folds(eps); fold_ep = {i: fold_scene[e['scene']] for i, e in eps.items()}
    X, y30, ys50, meta = V.build_features(dec, cl, platt); fold_row = np.array([fold_ep[i] for i in meta['identity']])
    if a.smoke_shuffle_labels:
        perm = np.random.default_rng(0).permutation(len(y30)); y30 = y30[perm]; ys50 = ys50[perm] if ys50 is not None else None
    cf = V.CF(dec, eps, cl, oc, platt); ep_goal = {}
    for k, d in dec.items():
        if 'goal' in d: ep_goal.setdefault(d['identity'], d['goal'])
    sing = ys50.astype(bool) if ys50 is not None else None
    hdr = dict(episodes=len(eps), covered=len(cf.covered), clusters=len(cl), pos30=int(y30.sum()), pos_s50=(int(ys50.sum()) if ys50 is not None else None),
               fold_episodes={k: sum(1 for i in eps if fold_ep[i] == k) for k in range(V.N_FOLDS)}, fold_clusters={k: int((fold_row == k).sum()) for k in range(V.N_FOLDS)},
               fold_scenes={k: sum(1 for s, f in fold_scene.items() if f == k) for k in range(V.N_FOLDS)})
    print(json.dumps(hdr), flush=True)
    json.dump(dict(fold_of_scene=fold_scene, seed=V.FOLD_SEED), open(out / 'folds.json', 'w'), indent=1)
    XA = X[:, V.cols('A')].astype(np.float32); X80 = X.astype(np.float32)
    arms = collections.OrderedDict(); infos = {}
    # --- B0: current recipe (hand 22 + PTv3, mlp, purity30)
    arms['B0'], qz_b0, infos['B0'] = crossfit(lambda tr, es, te: mlp_member(XA, Xp, y30, tr, es, te, train_mlp), fold_row, len(cl)); print('B0 done', round(time.time() - t0), flush=True)
    # --- V3G primary
    arms['V3G'], _, infos['V3G'] = crossfit(lambda tr, es, te: hgb_member(X80, y30, tr, es, te), fold_row, len(cl)); print('V3G done', round(time.time() - t0), flush=True)
    # --- secondary / report-only
    arms['V3M'], qz_v3m, infos['V3M'] = crossfit(lambda tr, es, te: mlp_member(X80, Xp, y30, tr, es, te, train_mlp), fold_row, len(cl)); print('V3M done', round(time.time() - t0), flush=True)
    arms['V3E'] = 0.5 * (arms['V3G'] + arms['V3M'])
    arms['HGB_A'], _, infos['HGB_A'] = crossfit(lambda tr, es, te: hgb_member(XA.astype(np.float64), y30, tr, es, te), fold_row, len(cl))
    for g in 'BCDEFG':
        keep = [j for j in range(X.shape[1]) if j not in set(V.cols(g))]; Xg = X[:, keep]
        arms[f'V3G_no{g}'], _, infos[f'V3G_no{g}'] = crossfit(lambda tr, es, te, Xg=Xg: hgb_member(Xg, y30, tr, es, te), fold_row, len(cl))
    print('ablations done', round(time.time() - t0), flush=True)
    if ys50 is not None:
        arms['V3G_s50'], _, infos['V3G_s50'] = crossfit(lambda tr, es, te: hgb_member(X80, ys50, tr, es, te), fold_row, len(cl))
    # --- references: deployed v2_1 verifier (fixed weights; in-sample on S2 training scenes) and the perfect verifier
    sys.path.insert(0, str(V.PUB / 'bare_depthspin_rerun_20261006_r1')); import p1_proposals as PP
    vck = torch.load(V.P1PKG / 'runs/verifier_v2_1_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
    vm = PP.VerifierMLP(PP.HAND_DIM, True); vm.load_state_dict(vck['state']); vm.eval()
    with torch.no_grad():
        q_dep = torch.sigmoid(vm(torch.tensor((np.array([r['hand'] for r in cl], np.float32) - np.asarray(vck['mu'], np.float32)) / np.asarray(vck['sd'], np.float32)), torch.tensor(Xp))).numpy().astype(np.float64)
    refs = dict(DEPLOYED_v2_1=q_dep, PERFECT=y30.astype(np.float64))
    # --- evaluation
    res = dict(schema='nav3r-verifier-v3-crossfit/v1', header=hdr, arms={}, refs={}, members=infos)
    contribs = {}; firsts_all = {}
    for name, q in list(arms.items()) + list(refs.items()):
        T = cf.table(q)
        er, contrib, firsts = episode_eval(cf, T, fold_ep, ep_goal, sing)
        cm = cluster_metrics(q, y30, meta, qz_b0 if name == 'B0' else (qz_v3m if name == 'V3M' else None), ys50)
        (res['arms'] if name in arms else res['refs'])[name] = dict(cluster=cm, episode=er); contribs[name] = contrib; firsts_all[name] = firsts
        if name == 'DEPLOYED_v2_1':
            ho = [i for i in cf.covered if fold_ep[i] in (0, 1)]
            res['refs'][name]['deployed_cell_0.6|2_heldout_f0f1'] = V.summarize(T, (0.6, 2), ho, cf)
            res['refs'][name]['deployed_cell_0.6|2_sel'] = V.summarize(T, (0.6, 2), [i for i in ho if fold_ep[i] == 0], cf)
            res['refs'][name]['deployed_cell_0.6|2_conf'] = V.summarize(T, (0.6, 2), [i for i in ho if fold_ep[i] == 1], cf)
        if name == 'PERFECT':
            for ps in (1, 2):
                res['refs'][name][f'bound_persist{ps}'] = V.summarize(T, (0.95, ps), cf.covered, cf)
                res['refs'][name][f'bound_persist{ps}_by_foldgroup'] = {g: V.summarize(T, (0.95, ps), [i for i in cf.covered if fold_ep[i] in fs], cf) for g, fs in (('sel_f0', (0,)), ('conf_f1', (1,)), ('heldout_f0f1', (0, 1)), ('train_f2-4', (2, 3, 4)))}
        print(name, json.dumps(dict(auroc=cm['auroc_all'], plain=er['plain_cell'], plain_net=er['plain_all']['net'], plain_prec=er['plain_all']['first_trigger_precision'], nested_net=er['nested_all']['net'],
                                    nested_prec=er['nested_all']['first_trigger_precision'], resc=er['nested_all']['rescued'], brok=er['nested_all']['broken'])), flush=True)
    # --- gate (PREREG): V3G vs B0, nested
    scenes = sorted({cf.scene[i] for i in cf.covered})

    def paired(a_, b_):
        per = collections.defaultdict(float)
        for i in cf.covered: per[cf.scene[i]] += contribs[a_][i] - contribs[b_][i]
        return V.boot_ci([per[s] for s in scenes])
    d_nested = paired('V3G', 'B0'); n3 = res['arms']['V3G']['episode']['nested_all']; nb = res['arms']['B0']['episode']['nested_all']
    G1 = d_nested['value'] >= 6; G2 = d_nested['ci95'][0] > 0; G3 = (n3['first_trigger_precision'] or 0) >= V.PREC_FLOOR
    res['gate'] = dict(delta_nested=d_nested, nested_V3G=n3, nested_B0=nb, G1_delta_ge_6=bool(G1), G2_ci_lower_gt_0=bool(G2), G3_v3_nested_precision_ge_0_90=bool(G3), verdict='PASS' if (G1 and G2 and G3) else 'FAIL')
    # descriptive paired contrasts (no gate)
    res['paired_descriptive'] = {f'{a_}-B0_nested': paired(a_, 'B0') for a_ in arms if a_ not in ('B0', 'V3G')}
    perb = collections.defaultdict(float)
    Tg = cf.table(arms['V3G']); Tb = cf.table(arms['B0']); c3 = tuple(res['arms']['V3G']['episode']['plain_cell']); cb = tuple(res['arms']['B0']['episode']['plain_cell'])
    for i in cf.covered: perb[cf.scene[i]] += V.contrib(Tg, c3 if c3[0] != 'NONE' else V.NONE_CELL, i) - V.contrib(Tb, cb if cb[0] != 'NONE' else V.NONE_CELL, i)
    res['paired_descriptive']['V3G-B0_plain'] = V.boot_ci([perb[s] for s in scenes])
    # gap to the perfect-verifier bound (persist of the V3G plain cell; NONE -> persist 2)
    ps = c3[1] if c3[0] != 'NONE' else 2; bound = res['refs']['PERFECT'][f'bound_persist{ps}']['net']
    res['gap_to_perfect'] = dict(persist=ps, bound_net=bound, B0_nested=nb['net'], V3G_nested=n3['net'], closed_fraction=((n3['net'] - nb['net']) / (bound - nb['net']) if bound != nb['net'] else None))
    print('GATE', json.dumps(res['gate']), flush=True)
    np.savez_compressed(out / 'oof_q.npz', **{k: v for k, v in arms.items()}, DEPLOYED_v2_1=q_dep, y30=y30, ys50=(ys50 if ys50 is not None else np.zeros(0)), key=meta['key'], fold_row=fold_row)
    # --- final V3G refit on all 600 (5 rotations: train 4 folds, early-stop on 1), plain cell
    if not a.no_final:
        fin = out / 'final'; fin.mkdir(exist_ok=True); members = []
        for es_f in range(V.N_FOLDS):
            tr = fold_row != es_f; es = fold_row == es_f; r = hgb_member(X80, y30, tr, es, es); members.append(dict(es_fold=es_f, model=r['model'], **r['info']))
        ck = dict(schema='nav3r-p1-verifier-v3/v1', family='HistGradientBoostingClassifier mean of 5 rotation members', hgb_kw=HGB_KW, feature_names=V.ALL_NAMES, groups=dict(V.GROUPS), label='purity_target>=0.3',
                  members=members, theta_q=(None if c3[0] == 'NONE' else c3[0]), persist=(None if c3[0] == 'NONE' else c3[1]), persist_radius_m=V.PERSIST_RADIUS_M, platt=dict(a=platt[0], b=platt[1]),
                  rows=str(Path(a.rows).resolve()), prereg=a.prereg, prereg_sha256=a.prereg_sha256, script_sha256=sha256(__file__), common_sha256=sha256(HERE / 'v3_common.py'))
        pickle.dump(ck, open(fin / 'verifier_v3_final.pkl', 'wb'))
        json.dump(dict(schema='nav3r-p1-v3-theta/v1', theta_q=ck['theta_q'], persist=ck['persist'], persist_radius_m=V.PERSIST_RADIUS_M, cell_source='plain OOF choice on all 600 train episodes (PREREG rule)',
                       plain=res['arms']['V3G']['episode']['plain_all'], gate_verdict=res['gate']['verdict'], members=[{k: v for k, v in m.items() if k != 'model'} for m in members],
                       verifier_sha256=sha256(fin / 'verifier_v3_final.pkl')), open(fin / 'theta_v3.json', 'w'), indent=1)
    res['provenance'] = dict(rows=str(Path(a.rows).resolve()), rows_run_ids=sorted({e['run_id'] for e in eps.values()}), outcomes=a.outcomes, outcomes_sha256=sha256(a.outcomes), calibration=a.calibration,
                             calibration_sha256=sha256(a.calibration), platt=platt, prereg=a.prereg, prereg_sha256=a.prereg_sha256, script_sha256=sha256(__file__), common_sha256=sha256(HERE / 'v3_common.py'),
                             seconds=round(time.time() - t0, 1), created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    json.dump(res, open(out / 'results.json', 'w'), indent=1, default=float)
    print('done', round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
