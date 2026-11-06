"""D2 step 1 (PREREG_DIRECTIONS_ZH.md): proposal-recall funnel -- diagnosis only, nothing is fitted.  Read-only elsewhere.
States: observed-target decisions of (a) train held-out (TA selection + confirmation, memfix train600 capture),
(b) val-36 and (c) E7X (LRU capture) -- the deployed geometry and the deployed point head s1_ft_e2.
Per state, recomputed from the encoded cloud exactly as r1_proposal_analysis_v1 does (0.10 m voxel 26-connected components
of points with p_goal > tau), but keeping components of every size:
  n_tgt      GT goal-instance points in the cloud
  n_tgt_hi   of those with p_goal > tau
  correct    a component of >= 30 points with goal-instance purity >= 0.5 exists (= a correct proposal exists)
Funnel class (tau 0.5, first matching):
  A not_in_cloud   n_tgt < 50
  B semantic_miss  n_tgt_hi < 30 (the head scores too few target points above tau to form any proposal)
  E correct_exists
  C merged_impure  some >= 30-point component holds target points but every such component has purity < 0.5
  D fragmented     target points above tau only in components < 30 points
E is split by the deployed acceptance chain (deployed purity30 verifier q of the analysis rows, theta 0.8):
  E1 best-q proposal is not a correct one | E2 q < 0.8 | E3 q <= Platt(best raw logit) | E4 rule D vetoed | E5 accepted.
Also: whether a correct component exists at tau 0.7 / 0.9 when none exists at 0.5 (what the D2 multi-tau pool can add),
the composition of merged components (other goal-category instances / other labelled / unlabelled), and the head's
argmax class on target points for semantic misses.  Reported for idhead-wrong (deployed identity head) observed states
(the prereg population), raw-MTU3D-wrong and all observed states.  Writes runs/d2_recall_funnel_v1.json.  One GPU.
"""
import collections, json, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
U = P / 'bare_und_improve_20261001_r1'
D = P / 'bare_r2_pointwise_semantics_20260920_r1'
S = P / 'bare_s1_pointsem_finetune_20260921_r1'
T = P / 'bare_paper_metrics_20260929_r1'
L = P / 'bare_train_semantic_labels_20260920_r1'
sys.path.insert(0, str(D))
from r2_train_pointsem_v2 import Head, load_cloud  # noqa: E402
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402

GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7
TAUS = (0.5, 0.7, 0.9); MINPTS = 30; VOX = 0.10; THETA_Q = 0.8; THETA_D = -54.21
SETS = {'train': dict(encoded=P / 'bare_memfix_capture_train600_20260921_r1/encoded_ft_e2', analysis=P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'),
        'val36': dict(encoded=P / 'bare_memfix_capture_val36_20260921_r1/encoded_ft_e2', analysis=P / 'bare_memfix_capture_val36_20260921_r1/runs_r1'),
        'e7x': dict(encoded=T / 'e7x_readout/encoded_lru_e7x', analysis=T / 'e7x_readout/r1_lru_e7x')}


def components(xyz):
    """26-connected 0.10 m voxel components (r1_proposal_analysis_v1.proposals without the size filter); per-point labels 0..n-1."""
    v = np.floor(xyz / VOX).astype(np.int64); v -= v.min(0)
    shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000:
        return None
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    return lab[v[:, 0], v[:, 1], v[:, 2]] - 1


def states():
    cal = json.load(open(S / 'runs/verifier_ft_e2_purity30/calibration.json'))['mtu3d_platt']
    platt = lambda lg: 1.0 / (1.0 + math.exp(-(float(cal['a']) * lg + float(cal['b']))))
    out = {}
    ta = torch.load(U / 'runs/ta_heads_v1.pt', weights_only=False)['rows']
    labels = {}
    for f in (L / 'out').glob('*/labels_*.jsonl'):
        for l in open(f):
            x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
    tr = []
    for k, r in ta.items():
        lab = labels[k]
        if not lab.get('observed_so_far'):
            continue
        pos = set(int(i) for i in lab['positives']); f = r['fused']['s_q_mlp_s42']
        tr.append(dict(key=k, scene=r['scene'], category=r['category'], partition=r['partition'], idhead=int(r['real_idx'][int(np.argmax(f))]) in pos,
                       raw=int(r['real_idx'][int(np.argmax(r['raw']))]) in pos, rule_d=float(f.max()) >= THETA_D, p_raw=platt(float(r['raw'].max()))))
    out['train'] = tr
    al = json.load(open(T / 'e7x_readout/e7_aligned_v1.json'))['rows']; dg = json.load(open(T / 'e7x_readout/e7x_diag_v1.json'))['rows']
    for name in ('val36', 'e7x'):
        pr = {r['key']: r for r in dg[name]}
        out[name] = [dict(key=r['key'], scene=r['scene'], category=r['category'], partition=name, idhead=bool(r['idhead']), raw=bool(r['raw_bare']), rule_d=bool(r['rule_d']),
                          p_raw=float(pr[r['key']]['p_raw'])) for r in al[name] if r['observed']]
    return out


def main():
    device = torch.device('cuda')
    head = Head().to(device); head.load_state_dict(torch.load(S / 'runs/s1_ft_e2/best_pointsem.pt', map_location='cpu', weights_only=False)['state']); head.eval()
    v = torch.load(S / 'runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt', map_location='cpu', weights_only=False)
    vm = MLP(len(v['hand']), bool(v['use_pt'])); vm.load_state_dict(v['state']); vm.eval()
    st = states(); res = {}; allrows = {}
    for name, cfg in SETS.items():
        rows_all = [json.loads(l) for l in open(cfg['analysis'] / 'proposal_rows.jsonl')]; feats_all = np.load(cfg['analysis'] / 'cluster_feats.npz')['feat']
        dec = {d['key']: d for d in json.load(open(cfg['analysis'] / 'r1_proposals.json'))['decision_rows']}
        sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - 0.5) < 1e-9 and r['key'] in dec]
        Xh = (np.array([hand_features(rows_all[i], dec[rows_all[i]['key']]['goal']) for i in sel], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
        with torch.no_grad():
            q = torch.sigmoid(vm(torch.tensor(Xh), torch.tensor(feats_all[sel].astype(np.float32)))).numpy()
        bestq = {}; anycorr = collections.defaultdict(bool)
        for j, i in enumerate(sel):
            r = rows_all[i]; k = r['key']; pur = float(r['purity_target'] or 0.0)
            anycorr[k] |= (pur >= 0.5)
            if k not in bestq or q[j] > bestq[k][0]:
                bestq[k] = (float(q[j]), pur >= 0.5)
        rows = []; skipped = collections.Counter()
        for s in st[name]:
            ident, d = s['key'].rsplit(':', 1); f = cfg['encoded'] / ('encoded_%s_%04d.npz' % (ident, int(d)))
            if not f.exists() or s['key'] not in dec:
                skipped['no_encoded_or_analysis'] += 1; continue
            z = load_cloud(str(f))
            if z is None:
                skipped['unaligned'] += 1; continue
            goal = str(z['goal_category']); gi = GOAL_CATS.index(goal)
            with torch.no_grad():
                feat = torch.from_numpy(z['feat'])
                Pm = torch.cat([F.softmax(head(feat[i:i + 131072].to(device).float()), -1).cpu() for i in range(0, len(feat), 131072)])
            prob = Pm[:, gi].numpy(); xyz = z['world_xyz'].astype(np.float32); tgt = z['is_target_instance'].astype(bool); c = z['gt_category'].astype(np.int64)
            row = dict(s, n_tgt=int(tgt.sum()), n_points=int(len(xyz)), tau={})
            if tgt.any():
                am = np.bincount(Pm[torch.from_numpy(tgt)].argmax(-1).numpy(), minlength=NC)
                row['tgt_argmax_hist'] = am.tolist(); row['tgt_mean_p'] = float(prob[tgt].mean())
            for tau in TAUS:
                m = np.nonzero(prob > tau)[0]; t = dict(n_tgt_hi=int(tgt[m].sum()), correct=False, big_target_comps=0, small_target_comps=0)
                if len(m):
                    lab = components(xyz[m])
                    if lab is None:
                        t['grid_too_large'] = True
                    else:
                        size = np.bincount(lab); nt = np.bincount(lab, weights=tgt[m].astype(np.float64), minlength=len(size))
                        pur = nt / np.maximum(size, 1); big = size >= MINPTS
                        t['correct'] = bool(np.any(big & (pur >= 0.5)))
                        t['big_target_comps'] = int(np.sum(big & (nt > 0))); t['small_target_comps'] = int(np.sum(~big & (nt > 0)))
                        t['tgt_hi_in_big'] = int(nt[big].sum()); t['tgt_hi_in_small'] = int(nt[~big].sum())
                        if np.any(big & (nt > 0)):
                            j = int(np.argmax(np.where(big, nt, -1)))  # the >= 30-point component holding the most target points
                            idx = m[lab == j]
                            t['main_comp'] = dict(size=int(size[j]), purity=float(pur[j]), other_goal_inst=float(np.mean((c[idx] == gi) & ~tgt[idx])),
                                                  other_labelled=float(np.mean((c[idx] >= 0) & (c[idx] != gi))), unlabelled=float(np.mean(c[idx] < 0)),
                                                  extent_max=float((xyz[idx].max(0) - xyz[idx].min(0)).max()))
                row['tau'][str(tau)] = t
            t5 = row['tau']['0.5']
            if row['n_tgt'] < 50:
                cls = 'A_not_in_cloud'
            elif t5['n_tgt_hi'] < MINPTS:
                cls = 'B_semantic_miss'
            elif t5['correct']:
                b = bestq.get(s['key'])
                if b is None or not b[1]:
                    cls = 'E1_ranked_below_wrong'
                elif b[0] < THETA_Q:
                    cls = 'E2_q_below_theta'
                elif b[0] <= s['p_raw']:
                    cls = 'E3_below_mtu3d_conf'
                elif s['rule_d']:
                    cls = 'E4_rule_d_veto'
                else:
                    cls = 'E5_accepted'
            elif t5['big_target_comps'] > 0:
                cls = 'C_merged_impure'
            else:
                cls = 'D_fragmented'
            row['cls'] = cls; row['analysis_has_correct'] = bool(anycorr.get(s['key'], False))
            row['alltau_adds_correct'] = (not t5['correct']) and any(row['tau'][str(x)]['correct'] for x in (0.7, 0.9))
            rows.append(row)
        def funnel(rs):
            cnt = collections.Counter(r['cls'] for r in rs); n = len(rs)
            return dict(n=n, counts={k: cnt[k] for k in sorted(cnt)}, frac={k: round(cnt[k] / max(n, 1), 3) for k in sorted(cnt)},
                        correct_exists=round(sum(r['cls'].startswith('E') for r in rs) / max(n, 1), 3),
                        alltau_adds_correct=sum(r['alltau_adds_correct'] for r in rs),
                        alltau_adds_by_class=dict(collections.Counter(r['cls'] for r in rs if r['alltau_adds_correct'])))
        pops = {'idhead_wrong': [r for r in rows if not r['idhead']], 'raw_wrong': [r for r in rows if not r['raw']], 'all_observed': rows}
        s_ = dict(skipped=dict(skipped), n=len(rows), consistency_correct_vs_analysis=sum(r['tau']['0.5']['correct'] == r['analysis_has_correct'] for r in rows), funnels={p: funnel(rs) for p, rs in pops.items()})
        bycat = collections.defaultdict(list)
        for r in pops['idhead_wrong']:
            bycat[r['category']].append(r)
        s_['idhead_wrong_by_category'] = {cat: funnel(rs) for cat, rs in sorted(bycat.items())}
        mc = [r['tau']['0.5']['main_comp'] for r in pops['idhead_wrong'] if r['cls'] == 'C_merged_impure' and 'main_comp' in r['tau']['0.5']]
        if mc:
            s_['merged_composition'] = {k: round(float(np.median([x[k] for x in mc])), 3) for k in ('size', 'purity', 'other_goal_inst', 'other_labelled', 'unlabelled', 'extent_max')}
        sm = [r for r in pops['idhead_wrong'] if r['cls'] == 'B_semantic_miss' and 'tgt_argmax_hist' in r]
        if sm:
            h = np.sum([r['tgt_argmax_hist'] for r in sm], 0); s_['semantic_miss_target_argmax'] = {(GOAL_CATS + ['other'])[i]: round(float(h[i] / h.sum()), 3) for i in range(NC)}
            s_['semantic_miss_median_tgt_mean_p'] = round(float(np.median([r['tgt_mean_p'] for r in sm])), 3)
        res[name] = s_; allrows[name] = rows
        print('\n== %s: %d observed states (skipped %s); recomputed correct-exists agrees with the analysis rows on %d' % (name, len(rows), dict(skipped), s_['consistency_correct_vs_analysis']), flush=True)
        for p, fn in s_['funnels'].items():
            print('  %-13s n %4d | %s | correct exists %.3f | multi-tau adds a correct proposal on %d %s' % (p, fn['n'], fn['frac'], fn['correct_exists'], fn['alltau_adds_correct'], fn['alltau_adds_by_class']), flush=True)
        print('  merged composition (median):', s_.get('merged_composition'))
        print('  semantic miss: target argmax share', s_.get('semantic_miss_target_argmax'), 'median mean p', s_.get('semantic_miss_median_tgt_mean_p'))
        for cat, fn in s_['idhead_wrong_by_category'].items():
            print('   %-11s n %3d %s' % (cat, fn['n'], fn['frac']))
    json.dump(dict(summary=res, rows=allrows), open(U / 'runs/d2_recall_funnel_v1.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
