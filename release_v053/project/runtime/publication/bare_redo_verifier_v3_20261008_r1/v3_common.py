"""verifier v3 (build-ver3, 2026-10-08): shared code of the train-only cross-fitted evaluation (PREREG_VERIFIER_V3_ZH.md).
* rows: p1v2_1_rows.load_rows (unchanged loader of bare_redo_p1_20261007_r1, or --common-dir)
* S2 scene folds: fold 0 = S2 selection scenes, fold 1 = S2 confirmation scenes, folds 2-4 = S2 training scenes (seeded permutation,
  greedy episode balance)
* features: groups A (deployed hand 22) / B (S1 7-class distribution) / C (shape + shell) / D (map observation) / E (decision
  context) / F (temporal, past decisions of the episode only) / G (MTU3D relation); labels purity30 (primary) / single-instance > 0.5
* counterfactual engine = exact p1_theta_q_e1p1_v1.episode semantics (E1+P1, no rule D, q >= theta and q > P_raw, persistence
  radius 1 m, first effective insertion at decision index >= 4, rescued / broken vs bare C0 success_010m)
* selection rule (floor + ties), scene-cluster bootstrap.
"""
import collections, json, math, sys
from pathlib import Path
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PUB = R / 'publication'
P1PKG = PUB / 'bare_redo_p1_20261007_r1'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
OUTCOMES = PUB / 'bare_redo_confirm_select_20261007_r1/bare_outcomes_C.json'
CALIB = P1PKG / 'runs/verifier_v2_1_purity30/calibration.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
THETAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; PERSISTS = [1, 2]; PERSIST_RADIUS_M = 1.0; MIN_IDX = 4
CELLS = [(t, p) for t in THETAS for p in PERSISTS]
PREC_FLOOR = 0.90; FOLD_SEED = 20261008; BOOT_SEED = 20260919; N_BOOT = 10000; N_FOLDS = 5
TEMPORAL_RADIUS_M = 1.0
NONE_CELL = ('NONE', 'NONE')


def load_rows(rows_dir, common_dir=P1PKG):
    sys.path.insert(0, str(common_dir))
    import p1v2_1_rows as RW
    return RW.load_rows(rows_dir)


def load_outcomes(path=OUTCOMES):
    oc = json.load(open(path))
    if oc.get('schema') != 'nav3r-redo-bare-outcomes-C/v1' or oc['confirm_rule'].get('adopted') != 'C0':
        raise RuntimeError('outcomes must be the C0 bare_outcomes_C.json')
    return oc


def load_platt(path=CALIB):
    c = json.load(open(path))['mtu3d_platt']; return float(c['a']), float(c['b'])


def p_raw_fn(platt):
    a, b = platt
    return lambda lg: 1.0 / (1.0 + math.exp(-(a * float(lg) + b))) if lg is not None else 0.0


# ------------------------------------------------------------------ folds
def scene_folds(eps):
    split = json.load(open(SPLIT)); n_by = collections.Counter(e['scene'] for e in eps.values())
    fold = {s: 0 for s in split['selection_scenes']}; fold.update({s: 1 for s in split['confirmation_scenes']})
    ts = sorted(split['training_scenes']); rng = np.random.default_rng(FOLD_SEED); order = [ts[i] for i in rng.permutation(len(ts))]
    load = {2: 0, 3: 0, 4: 0}
    for s in order:
        f = min((load[k], k) for k in (2, 3, 4))[1]; fold[s] = f; load[f] += n_by.get(s, 0)
    for ident, e in eps.items():
        want = {'selection': 0, 'confirmation': 1}.get(e['partition'])
        if e['scene'] not in fold: raise RuntimeError(f'scene outside S2 split {e["scene"]}')
        if want is not None and fold[e['scene']] != want: raise RuntimeError('fold / partition mismatch')
        if want is None and fold[e['scene']] not in (2, 3, 4): raise RuntimeError('training scene not in folds 2-4')
    return fold


# ------------------------------------------------------------------ features
GROUPS = collections.OrderedDict([
    ('A', ['mean_p', 'max_p', 'p_q10', 'p_q50', 'p_q90', 'log_n', 'log_n_hi', 'ext_max', 'ext_mid', 'ext_min', 'height_bottom', 'height_top', 'height_center', 'dist_cam_xz',
           'overlaps_candidate', 'dist_nearest_candidate'] + [f'cat_{c}' for c in GOAL_CATS]),
    ('B', [f'p7_{c}' for c in GOAL_CATS + ['other']] + ['frac_argmax_goal', 'entropy', 'p_confuse', 'margin_q10', 'margin_q50'] + [f'hist_{b}' for b in ('50', '60', '70', '80', '90')]),
    ('C', ['lin', 'plan', 'scat', 'nrm_y', 'maj_y', 'sd1', 'log_vox05', 'log_bbox_vol', 'log_density', 'shell_log_ratio', 'shell_pg_mean', 'shell_frac_p03', 'shell_frac_argmax']),
    ('D', ['lconf_mean', 'lconf_q10', 'lobs_mean', 'log_age_med', 'frac_age0', 'obs_d_mean', 'obs_d_min', 'obs_d_q90']),
    ('E', ['rank', 'log_n_clusters_all', 'share_above_tau', 'size_ratio_max', 'log_decision_index', 'log_n_points']),
    ('F', ['log_n_past_match', 'frac_past_match', 'streak_prev', 'max_past_mean_p', 'max_past_logn', 'log_since_first_match']),
    ('G', ['log_n_ov', 'ov_is_argmax', 'ov_rank_frac', 'margin_best_ov', 'praw_ov', 'praw_best', 'd_argmax', 'log_n_real']),
])
ALL_NAMES = [n for g in GROUPS.values() for n in g]


def build_features(dec, cl, platt):
    """-> X [n_clusters, 80] float64 (column order ALL_NAMES), y30, ys50 (None if 'lab' missing), meta dict of arrays."""
    praw = p_raw_fn(platt); n = len(cl)
    X = np.zeros((n, len(ALL_NAMES)), np.float64); col = {nm: j for j, nm in enumerate(ALL_NAMES)}
    by_key = collections.defaultdict(list)
    for i, r in enumerate(cl): by_key[r['key']].append(i)
    # past evidence per episode: decision index -> list of (centre, mean_p, log n); supported decisions with a cloud
    ep_dec = collections.defaultdict(dict)
    for k, d in dec.items():
        if d.get('has_cloud') and d.get('reason') != 'category_not_supported': ep_dec[d['identity']][d['decision']] = k
    hist = {}
    for ident, dd in ep_dec.items():
        hist[ident] = {i: [(np.asarray(cl[c]['center'], np.float64), cl[c]['mean_p'], math.log(cl[c]['n'])) for c in by_key.get(k, [])] for i, k in dd.items()}
    for i, r in enumerate(cl):
        d = dec[r['key']]; v = r['v3']; ident = r['identity']; di = r['decision']; nn = r['n']; ctr = np.asarray(r['center'], np.float64)
        X[i, :22] = r['hand']
        s1 = v['s1']; b = [*s1['p7'], s1['frac_argmax'], s1['ent'], s1['pconf'], *s1['margin_q'], *s1['hist']]
        X[i, col['p7_bed']:col['p7_bed'] + len(b)] = b
        sh = v['shape']; se = v['shell']
        X[i, col['lin']:col['lin'] + 13] = [sh['lin'], sh['plan'], sh['scat'], sh['nrm_y'], sh['maj_y'], sh['sd1'], math.log(max(sh['vox05'], 1)), math.log(max(sh['bbox_vol'], 1e-6)),
                                            math.log(nn / max(sh['vox05'], 1)), math.log((se['n'] + 1.0) / nn), se['pg_mean'], se['frac_p03'], se['frac_argmax']]
        o = v['obs']
        X[i, col['lconf_mean']:col['lconf_mean'] + 8] = [o['lconf_mean'], o['lconf_q10'], o['lobs_mean'], math.log1p(o['age_med']), o['frac_age0'], o['d_mean'], o['d_min'], o['d_q90']]
        sib = [cl[c]['n'] for c in by_key[r['key']]]
        X[i, col['rank']:col['rank'] + 6] = [r['rank'], math.log1p(d['n_clusters_all']), nn / max(d['n_above_tau'], 1), nn / max(sib), math.log1p(di), math.log(max(d['n_points'], 1))]
        # temporal (past decisions only)
        H = hist.get(ident, {}); past = sorted(j for j in H if j < di); matched = []
        for j in past:
            mm = [(mp, ln) for (c, mp, ln) in H[j] if float(np.linalg.norm(c - ctr)) <= TEMPORAL_RADIUS_M]
            if mm: matched.append((j, max(x[0] for x in mm), max(x[1] for x in mm)))
        mj = {m[0] for m in matched}; streak = 0; j = di - 1
        while j in mj: streak += 1; j -= 1
        X[i, col['log_n_past_match']:col['log_n_past_match'] + 6] = [math.log1p(len(matched)), len(matched) / max(len(past), 1), streak, max((m[1] for m in matched), default=0.0),
                                                                    max((m[2] for m in matched), default=0.0), math.log1p(di - matched[0][0]) if matched else 0.0]
        # MTU3D relation (deployed overlap rule |c - ctr| <= half + 0.15)
        cd = d['v3d']; cc = np.asarray(cd['cand_c'], np.float64).reshape(-1, 3); hr = np.asarray(cd['cand_hr'], np.float64).reshape(-1, 3); lg = np.asarray(cd['cand_lg'], np.float64)
        best = d.get('best_raw_logit')
        if len(lg):
            ins = np.all(np.abs(cc - ctr) <= hr + 0.15, axis=1); am = int(np.argmax(lg)); rank_of = np.argsort(np.argsort(-lg, kind='stable'), kind='stable')
            if ins.any():
                jo = np.nonzero(ins)[0][np.argmax(lg[ins])]; ovl = float(lg[jo])
                g = [math.log1p(int(ins.sum())), float(ins[am]), rank_of[jo] / len(lg), float(lg.max() - ovl), praw(ovl)]
            else:
                g = [0.0, 0.0, 1.0, 20.0, 0.0]
            g += [praw(best), float(np.linalg.norm(cc[am] - ctr)), math.log1p(len(lg))]
        else:
            g = [0.0, 0.0, 1.0, 20.0, 0.0, 0.0, 20.0, 0.0]
        X[i, col['log_n_ov']:col['log_n_ov'] + 8] = g
    if not np.isfinite(X).all(): raise RuntimeError('non-finite feature')
    y30 = np.array([r['purity_target'] >= 0.3 for r in cl], np.int64)
    ys50 = np.array([r['v3']['lab']['sing_share'] > 0.5 for r in cl], np.int64) if all('lab' in r['v3'] for r in cl) else None
    meta = dict(key=np.array([r['key'] for r in cl]), identity=np.array([r['identity'] for r in cl]), decision=np.array([r['decision'] for r in cl]), rank=np.array([r['rank'] for r in cl]),
                goal=np.array([dec[r['key']]['goal'] for r in cl]), n=np.array([r['n'] for r in cl]), purity=np.array([r['purity_target'] for r in cl]))
    return X, y30, ys50, meta


def cols(groups):
    return [j for j, nm in enumerate(ALL_NAMES) if any(nm in GROUPS[g] for g in groups)]


# ------------------------------------------------------------------ counterfactual engine (p1_theta_q_e1p1_v1 semantics)
class CF:
    def __init__(self, dec, eps, cl, outcomes, platt, sing=None):
        self.eps = eps; praw = p_raw_fn(platt)
        self.by_ep = collections.defaultdict(dict)
        for k, d in dec.items(): self.by_ep[d['identity']][d['decision']] = k
        self.prw = {k: praw(d.get('best_raw_logit')) for k, d in dec.items()}
        self.cl_key = [r['key'] for r in cl]; self.ok = np.array([r['purity_target'] >= 0.3 for r in cl]); self.ctr = np.array([r['center'] for r in cl], np.float64)
        self.sing = sing
        self.n = {i: int(e['n_decisions_record']) for i, e in eps.items()}
        self.succ = {}
        for i in eps:
            o = outcomes['episodes'][i]
            if o.get('cf_step') is not None: raise RuntimeError('C0 outcomes must have cf_step null')
            self.succ[i] = bool(o['success_010m'])
        self.covered = sorted(i for i in eps if all(j in self.by_ep[i] for j in range(self.n[i])))
        self.scene = {i: eps[i]['scene'] for i in eps}

    def best(self, q):
        b = {}
        for i, k in enumerate(self.cl_key):
            if k not in b or q[i] > q[b[k]]: b[k] = i
        return b

    def episode(self, ident, q, best, theta, persist):
        dd = self.by_ep[ident]; n = self.n[ident]; cnt = collections.Counter(); streak = None
        for i in range(n):
            c = best.get(dd[i])
            if c is None or q[c] < theta: continue
            if q[c] <= self.prw[dd[i]]: cnt['vetoed_p_raw'] += 1; continue
            if streak is not None and streak[0] == i - 1 and float(np.linalg.norm(self.ctr[c] - streak[2])) <= PERSIST_RADIUS_M: streak = (i, streak[1] + 1, self.ctr[c])
            else: streak = (i, 1, self.ctr[c])
            if streak[1] < persist: cnt['persistence_pending'] += 1; continue
            if i < MIN_IDX: cnt['inert_index_lt4'] += 1; continue
            return dict(i=i, n=n, c=c, ok=bool(self.ok[c])), cnt
        return None, cnt

    def table(self, q):
        """per cell: {ident: (triggered, ok, rescued, broken, i, cluster)} for covered episodes + counters."""
        best = self.best(q); T = {}
        for cell in CELLS:
            rows = {}; cnts = collections.Counter()
            for ident in self.covered:
                f, cnt = self.episode(ident, q, best, *cell); cnts.update({(ident, k): v for k, v in cnt.items()})
                s = self.succ[ident]
                if f is None: rows[ident] = (0, 0, 0, 0, -1, -1)
                else: rows[ident] = (1, int(f['ok']), int((not s) and f['ok']), int(s and (not f['ok']) and f['i'] < f['n'] - 1), f['i'], f['c'])
            T[cell] = dict(rows=rows, cnt=cnts)
        return T


def summarize(T, cell, idents, cf=None):
    if cell == NONE_CELL:
        return dict(covered=len(idents), triggered=0, first_trigger_correct=0, rescued=0, broken=0, net=0, first_trigger_precision=None)
    rows = T[cell]['rows']; tr = sum(rows[i][0] for i in idents); ok = sum(rows[i][1] for i in idents); re = sum(rows[i][2] for i in idents); br = sum(rows[i][3] for i in idents)
    out = dict(covered=len(idents), triggered=tr, first_trigger_correct=ok, rescued=re, broken=br, net=re - br, first_trigger_precision=(ok / tr if tr else None))
    if cf is not None:
        out['failures'] = sum(not cf.succ[i] for i in idents); out['successes'] = len(idents) - out['failures']
        idset = set(idents); c = T[cell]['cnt']
        for k in ('vetoed_p_raw', 'persistence_pending', 'inert_index_lt4'): out[k] = sum(v for (ii, kk), v in c.items() if kk == k and ii in idset)
    return out


def choose(T, idents):
    """PREREG: eligible = cells with >= 1 trigger and first-trigger precision >= PREC_FLOOR on these episodes; NONE (no insertion,
    net 0) is always eligible and ranks as theta = +inf; choose max net, ties -> higher theta_q, then persist 2."""
    best = (0, math.inf, math.inf); cell = NONE_CELL
    for c in CELLS:
        s = summarize(T, c, idents)
        if s['triggered'] == 0 or s['first_trigger_precision'] < PREC_FLOOR: continue
        key = (s['net'], c[0], c[1])
        if key > best: best = key; cell = c
    return cell


def contrib(T, cell, ident):
    if cell == NONE_CELL: return 0
    r = T[cell]['rows'][ident]; return r[2] - r[3]


def boot_ci(per_scene_vals, n_boot=N_BOOT, seed=BOOT_SEED):
    sc = np.asarray(per_scene_vals, np.float64); rng = np.random.default_rng(seed)
    bs = sc[rng.integers(0, len(sc), (n_boot, len(sc)))].sum(1)
    return dict(n_scenes=int(len(sc)), value=float(sc.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_le_0=float((bs <= 0).mean()))


# ------------------------------------------------------------------ cluster metrics
def auroc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0: return None
    order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    u, inv = np.unique(s, return_inverse=True); sums = np.bincount(inv, weights=ranks); cnt = np.bincount(inv); ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def prec_at_recall(s, y, rec):
    s = np.asarray(s); y = np.asarray(y, bool); order = np.argsort(-s, kind='stable'); ys = y[order]; tp = np.cumsum(ys); recall = tp / max(y.sum(), 1)
    k = int(np.argmax(recall >= rec)) if (recall >= rec).any() else len(ys) - 1
    return float(tp[k] / (k + 1))
