"""Understanding read-out on the official E7 val-36 states with point-cloud GOAL-MASS evidence from the R2 point-wise head
(fixed-geometry reconstruction clouds, encoded_val36_fixed).

Per real MTU3D candidate: goal-mass features from the head's per-point goal-category probability inside the candidate
box (+0.15 m): mean_p, max_p, log1p(n_points), frac(p>0.5), log1p(n_hi).  Scorers:
  bare      : MTU3D ground logit (must match the E7 cache within 1e-3, else the state is skipped)
  pointonly : mean_p (pure point-cloud identity ranking)
  fused     : logistic([logit, mean_p, max_p, log1p n, frac_hi, log1p n_hi]) fitted on TRAINING-partition decisions of the
              train captures (true-instance labels); nothing is fitted on val.
  fused_lin : logit + beta * log(mean_p + 1e-4), beta chosen on the SELECTION partition (grid), reported on E7.
Candidate-set extension (proposals): the top proposal (tau, minpts from the selection partition) is added as an extra
candidate; a state counts as correct if the argmax choice is a positive candidate OR a proposal with goal-instance purity
>= 0.5 (GT instance labels of the val clouds).  Reported separately as 'OSG-Acc with proposals'.
Metrics follow u_eval_heads_e7_v2 (OSG-Acc over observed-target states, Top1/MRR/hit3 over positive states, uncond OSG),
scene-cluster bootstrap CIs vs bare.  mtu3d env.
Usage: python r1_goalmass_e7_v1.py --head best_pointsem.pt --encoded-train DIR --encoded-val DIR --labels DIR --gt-index DIR --out DIR [--train-limit 800]
"""
import argparse, glob, json, os, sys, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
E7 = R / 'publication/bare_e7_understanding36_20260918_r3'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7; VOX = 0.10
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_train_pointsem_v2 import Head, load_cloud, load_index  # noqa: E402
from r1_calibrate_proposals_v1 import logistic_fit, logistic_predict, auroc  # noqa: E402


def rank_metrics(scores, ids, positives):
    pos = set(positives) & set(ids); x = np.asarray(scores, float)
    order = sorted(ids, key=lambda i: (-x[i], i)); ranks = [j + 1 for j, i in enumerate(order) if i in pos]; first = ranks[0] if ranks else None
    return dict(top1=float(first == 1), mrr=(1 / first) if first else 0.0, hit3=float(first is not None and first <= 3))


def boot(pairs, n=10000, seed=20260919):
    rng = np.random.default_rng(seed); by = collections.defaultdict(list)
    for s, v in pairs: by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]
    if not keys: return None
    est = float(np.concatenate(arrs).mean()); out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, len(keys), len(keys)); out[i] = np.concatenate([arrs[j] for j in pick]).mean()
    return dict(est=est, ci95=[float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))])


def cand_features(z, prob):
    ql = z['query_locs_mtu3d']; real = z['real_obj_mask'].astype(bool); xyz = z['world_xyz']; rows = {}
    for i in np.nonzero(real)[0]:
        c = np.array([ql[i, 0], ql[i, 2], ql[i, 1]]); h = np.array([ql[i, 3], ql[i, 5], ql[i, 4]]) * 0.5 + 0.15
        inside = np.all(np.abs(xyz - c) <= h, axis=1); n = int(inside.sum()); p = prob[inside]
        rows[int(i)] = [float(p.mean()) if n else 0.0, float(p.max()) if n else 0.0, float(np.log1p(n)), float((p > 0.5).mean()) if n else 0.0, float(np.log1p((p > 0.5).sum())) if n else 0.0]
    return rows


def proposals(xyz, prob, tau, minpts):
    m = np.nonzero(prob > tau)[0]
    if len(m) < minpts: return []
    v = np.floor(xyz[m] / VOX).astype(np.int64); v -= v.min(0); shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000: return []
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1; lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3))); pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    return [m[pl == c] for c in range(1, n + 1) if (pl == c).sum() >= minpts]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--head', required=True); ap.add_argument('--encoded-train', required=True); ap.add_argument('--encoded-val', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--train-limit', type=int, default=800); ap.add_argument('--tau', type=float, default=0.9); ap.add_argument('--minpts', type=int, default=50); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); device = torch.device('cuda')
    head = Head().to(device); head.load_state_dict(torch.load(a.head, map_location='cpu', weights_only=False)['state']); head.eval()

    def predict(z, gi):
        feat = torch.from_numpy(z['feat'])
        with torch.no_grad(): P = torch.cat([F.softmax(head(feat[i:i + 131072].to(device).float()), -1).cpu() for i in range(0, len(feat), 131072)])
        return P[:, gi].numpy()
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = load_index(a.gt_index)
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    # ---- training-partition candidate rows (goal-mass features + true labels) -> logistic scorer; selection -> beta grid
    rng = np.random.default_rng(a.seed); rows_by_part = {'training': [], 'selection': []}
    files = sorted(glob.glob(a.encoded_train + '/encoded_*.npz')); rng.shuffle(files); counts = collections.Counter()
    for f in files:
        base = os.path.basename(f)[len('encoded_'):-4]; ident, dec = base.rsplit('_', 1); p = part.get(ident_scene.get(ident))
        if p not in rows_by_part or counts[p] >= (a.train_limit if p == 'training' else a.train_limit // 3): continue
        lab = labels.get(f'{ident}:{int(dec)}')
        if lab is None: continue
        z = load_cloud(f)
        if z is None: continue
        goal = str(z['goal_category'])
        if goal not in GOAL_CATS: continue
        prob = predict(z, GOAL_CATS.index(goal)); feats = cand_features(z, prob); lg = z['baseline_ground_logits']; pos = set(lab['positives'])
        for i, x in feats.items(): rows_by_part[p].append(dict(key=f'{ident}:{dec}', x=[float(lg[i])] + x, y=int(i in pos)))
        counts[p] += 1
    tr = rows_by_part['training']; se = rows_by_part['selection']
    Xtr = np.array([r['x'] for r in tr]); ytr = np.array([r['y'] for r in tr]); Xse = np.array([r['x'] for r in se]); yse = np.array([r['y'] for r in se])
    scorer = logistic_fit(Xtr, ytr)
    # per-decision top-1 on selection for beta grid (fused_lin) and for the logistic scorer
    def top1_rate(rows, score_fn):
        by = collections.defaultdict(list)
        for r in rows: by[r['key']].append(r)
        hits = [];
        for k, rs in by.items():
            if not any(r['y'] for r in rs): continue
            s = [score_fn(np.asarray(r['x'])) for r in rs]; hits.append(int(rs[int(np.argmax(s))]['y']))
        return float(np.mean(hits)) if hits else None, len(hits)
    betas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]; grid = {}
    for b in betas: grid[b] = top1_rate(se, lambda x, b=b: x[0] + b * np.log(x[1] + 1e-4))
    beta = max(betas, key=lambda b: (grid[b][0] or -1, -b))
    sel_logistic = top1_rate(se, lambda x: float(logistic_predict(scorer, x[None])[0]))
    train_info = dict(n_train_rows=len(tr), n_train_pos=int(ytr.sum()), n_train_decisions=counts['training'], n_sel_decisions=counts['selection'], train_auroc_logit=auroc(Xtr[:, 0], ytr), train_auroc_meanp=auroc(Xtr[:, 1], ytr),
                      train_auroc_logistic=auroc(logistic_predict(scorer, Xtr), ytr), sel_auroc_logit=auroc(Xse[:, 0], yse) if len(se) else None, sel_auroc_meanp=auroc(Xse[:, 1], yse) if len(se) else None,
                      sel_auroc_logistic=auroc(logistic_predict(scorer, Xse), yse) if len(se) else None, sel_top1_by_beta={str(b): grid[b] for b in betas}, beta=beta, sel_top1_logistic=sel_logistic, scorer=scorer)
    print(json.dumps({k: v for k, v in train_info.items() if k != 'scorer'}), flush=True)
    # ---- E7 states
    states = json.load(open(E7 / 'replay_bare_r1/state_metrics.json')); rows = []; skipped = collections.Counter()
    for st in states:
        f = Path(a.encoded_val) / f"encoded_{st['identity']}_{int(st['decision']):04d}.npz"
        if not f.exists(): skipped['no_encoded'] += 1; continue
        z = load_cloud(f)
        if z is None: skipped['unaligned'] += 1; continue
        orig = torch.load(st['cache_path'], map_location='cpu', weights_only=False); ob = orig['baseline_ground_logits'][0].float().numpy(); lg = z['baseline_ground_logits']
        if len(ob) != len(lg) or np.abs(ob - lg).max() > 1e-3: skipped['state_mismatch'] += 1; continue
        label = json.load(open(st['source_label'])); positives = [int(i) for i in label['positive_candidates']]
        goal = st['category']
        if goal not in GOAL_CATS: skipped['category'] += 1; continue
        gi = GOAL_CATS.index(goal); prob = predict(z, gi); feats = cand_features(z, prob); ids = sorted(feats)
        scores = {'bare': {i: float(lg[i]) for i in ids}, 'pointonly': {i: feats[i][0] for i in ids}, 'fused': {i: float(logistic_predict(scorer, np.asarray([[float(lg[i])] + feats[i]]))[0]) for i in ids},
                  'fused_lin': {i: float(lg[i]) + beta * float(np.log(feats[i][0] + 1e-4)) for i in ids}}
        full = lambda d: np.array([d.get(i, -1e9) for i in range(len(lg))])
        row = dict(identity=st['identity'], scene=st['scene'], category=goal, observed=bool(st['observed']), positive=bool(st['positive']), stage=st['stage'], n_real=len(ids), n_pos=len(positives), values={}, proposal={})
        for n, d in scores.items(): row['values'][n] = rank_metrics(full(d), ids, positives)
        # proposals: top proposal by mean_p; correct if goal-instance purity >= 0.5 (val GT instance labels)
        xyz = z['world_xyz']; tgt = z['is_target_instance'].astype(bool); ps = proposals(xyz, prob, a.tau, a.minpts)
        top = max(ps, key=lambda idx: prob[idx].mean()) if ps else None
        row['proposal'] = dict(n=len(ps), top_mean_p=float(prob[top].mean()) if top is not None else None, top_correct=bool(tgt[top].mean() >= 0.5) if top is not None else None, target_pts_in_cloud=int(tgt.sum()))
        # union decision: candidate argmax under 'fused' vs top proposal: choose the proposal when its calibrated prob exceeds the best candidate's
        best_c = max(ids, key=lambda i: scores['fused'][i]) if ids else None; pc = scores['fused'][best_c] if best_c is not None else -1
        row['union'] = {}
        for thr in (0.5, 0.7, 0.9):
            take_prop = top is not None and row['proposal']['top_mean_p'] >= thr and row['proposal']['top_mean_p'] > pc
            row['union'][str(thr)] = dict(choice='proposal' if take_prop else 'candidate', correct=bool(row['proposal']['top_correct']) if take_prop else bool(best_c in set(positives)) if best_c is not None else False)
        rows.append(row)
    obs = [r for r in rows if r['observed']]; posr = [r for r in rows if r['positive']]
    res = dict(args=vars(a), train_info={k: v for k, v in train_info.items()}, n_states=len(rows), skipped=dict(skipped), readouts={}, proposals={}, union={})
    for n in ('bare', 'pointonly', 'fused', 'fused_lin'):
        rd = dict(osg_acc_observed=float(np.mean([r['values'][n]['top1'] for r in obs])), n_observed=len(obs), top1_positive_states=float(np.mean([r['values'][n]['top1'] for r in posr])), n_positive_states=len(posr),
                  mrr_positive=float(np.mean([r['values'][n]['mrr'] for r in posr])), hit3_positive=float(np.mean([r['values'][n]['hit3'] for r in posr])), unconditional_osg=float(np.mean([r['values'][n]['top1'] for r in rows])),
                  by_category={c: float(np.mean([r['values'][n]['top1'] for r in obs if r['category'] == c])) for c in sorted({r['category'] for r in obs})})
        if n != 'bare':
            rd['delta_osg_observed_vs_bare'] = boot([(r['scene'], r['values'][n]['top1'] - r['values']['bare']['top1']) for r in obs]); rd['delta_top1_positive_vs_bare'] = boot([(r['scene'], r['values'][n]['top1'] - r['values']['bare']['top1']) for r in posr])
            rd['rescued'] = sum(1 for r in obs if r['values'][n]['top1'] > r['values']['bare']['top1']); rd['broken'] = sum(1 for r in obs if r['values'][n]['top1'] < r['values']['bare']['top1'])
        res['readouts'][n] = rd
    seen = [r for r in obs if r['proposal']['target_pts_in_cloud'] >= 50]; nopos = [r for r in seen if not r['positive']]
    res['proposals'] = dict(tau=a.tau, minpts=a.minpts, observed_states=len(obs), observed_with_target_pts=len(seen), observed_without_positive_candidate=len(nopos),
                            top_correct_rate_seen=float(np.mean([bool(r['proposal']['top_correct']) for r in seen])) if seen else None, top_correct_rate_no_positive=float(np.mean([bool(r['proposal']['top_correct']) for r in nopos])) if nopos else None,
                            states_with_any_proposal=sum(1 for r in rows if r['proposal']['n']), false_top_rate_unobserved=float(np.mean([r['proposal']['top_correct'] is False for r in rows if not r['observed'] and r['proposal']['n']])) if any((not r['observed'] and r['proposal']['n']) for r in rows) else None)
    for thr in ('0.5', '0.7', '0.9'):
        u = [(r['scene'], float(r['union'][thr]['correct']) - r['values']['bare']['top1']) for r in obs]
        res['union'][thr] = dict(osg_acc_observed_union=float(np.mean([r['union'][thr]['correct'] for r in obs])), delta_vs_bare=boot(u), proposal_choice_rate=float(np.mean([r['union'][thr]['choice'] == 'proposal' for r in rows])),
                                 unconditional_union=float(np.mean([r['union'][thr]['correct'] for r in rows])))
    json.dump(dict(summary=res, rows=rows), open(out / 'goalmass_e7.json', 'w'), indent=1, default=float)
    print('states', len(rows), 'skipped', dict(skipped))
    for n, rd in res['readouts'].items():
        d = rd.get('delta_osg_observed_vs_bare')
        print(f"{n:10s} OSG-Acc(observed {rd['n_observed']})={rd['osg_acc_observed']*100:.2f}%  Top1(pos {rd['n_positive_states']})={rd['top1_positive_states']*100:.2f}%  MRR={rd['mrr_positive']:.3f}  hit3={rd['hit3_positive']*100:.1f}%  uncond OSG={rd['unconditional_osg']*100:.2f}%" + (f"  dOSG={d['est']*100:+.2f} pp CI[{d['ci95'][0]*100:+.1f},{d['ci95'][1]*100:+.1f}] resc/brok={rd['rescued']}/{rd['broken']}" if d else ''))
    print('proposals', json.dumps(res['proposals']))
    for thr, u in res['union'].items(): print('union thr', thr, json.dumps(u))


if __name__ == '__main__':
    main()
