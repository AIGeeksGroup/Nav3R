"""R1 feasibility read-out: point-cloud goal PROPOSALS from the point-wise semantic head (R2 v2) on encoded fixed
reconstruction clouds of bare on-policy trajectories, scored against GT instance labels and joined with the bare
episode outcome.

Per decision: proposals = voxel (0.10 m) connected components of points with p_goal > tau, >= minpts points.
Per proposal: size, mean/max p_goal, world center, target purity (fraction of points on the episode's goal instance),
goal-category purity, unlabelled fraction, distance to the seen target centroid, overlap with an existing MTU3D
real-object candidate box (+0.15 m margin), distance to the nearest candidate center.
Decision level: recall of the seen target (>= 50 GT points in cloud), split by whether MTU3D had a TRUE goal candidate
(labels jsonl) at that decision; semantic precision; false proposals per decision.
Episode level (official StopSR@0.25 = stop_called and final DTG <= 0.25 m; first-order counterfactual on the fixed bare trajectory): policy 'go to the top proposal when its score
>= theta' -> rescued bare failures (first trigger is a correct proposal) vs broken bare successes (an incorrect trigger
before the bare's final decision); theta chosen on the selection partition, reported on confirmation.
mtu3d env.  Usage: python r1_proposal_analysis_v1.py --encoded DIR [DIR ...] --head best_pointsem.pt --labels DIR
       --gt-index DIR --records-glob 'GLOB' --out DIR [--partitions selection,confirmation]
"""
import argparse, glob, json, os, collections
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']; NC = 7
TAUS = [0.5, 0.7, 0.9]; MINPTS = 30; VOX = 0.10
THETAS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_train_pointsem_v2 import Head, load_cloud, load_index  # noqa: E402


def proposals(xyz, prob, tau, minpts):
    m = np.nonzero(prob > tau)[0]
    if len(m) < minpts: return []
    v = np.floor(xyz[m] / VOX).astype(np.int64); v -= v.min(0)
    shape = tuple(int(x) + 1 for x in v.max(0))
    if np.prod(shape) > 60_000_000: return []
    grid = np.zeros(shape, np.uint8); grid[v[:, 0], v[:, 1], v[:, 2]] = 1
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    pl = lab[v[:, 0], v[:, 1], v[:, 2]]
    return [m[pl == c] for c in range(1, n + 1) if (pl == c).sum() >= minpts]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--encoded', nargs='+', required=True); ap.add_argument('--head', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True)
    ap.add_argument('--records-glob', required=True); ap.add_argument('--out', required=True); ap.add_argument('--partitions', default='selection,confirmation'); ap.add_argument('--all-partitions', action='store_true'); ap.add_argument('--e7-states', default=''); ap.add_argument('--oracle-semantics', action='store_true', help='upper bound: p_goal = 1 on GT goal-category points (perfect point-wise head)'); ap.add_argument('--dump-cluster-feats', action='store_true', help='write cluster_feats.npz (mean PTv3 feature per proposal, fp16) aligned with proposal_rows.jsonl')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head = Head().to(device)
    if not a.oracle_semantics: head.load_state_dict(torch.load(a.head, map_location='cpu', weights_only=False)['state'])
    head.eval()
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = load_index(a.gt_index); parts = set(a.partitions.split(','))
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    if a.e7_states:
        # val-36 official semantic candidate labels (E7 state_metrics.json -> source_label files)
        for st in json.load(open(a.e7_states)):
            try: lab = json.load(open(st['source_label']))
            except Exception: continue
            labels[f"{st['identity']}:{int(st['decision'])}"] = dict(identity=st['identity'], decision_index=int(st['decision']), positives=[int(i) for i in lab.get('positive_candidates', [])])
    records = {}
    for f in glob.glob(a.records_glob):
        for l in open(f):
            if l.strip() and l.endswith('\n'):
                r = json.loads(l)
                if r.get('status') == 'complete': records.setdefault(r['identity_sha256'], r)
    files = sorted(f for d in a.encoded for f in glob.glob(d + '/encoded_*.npz'))
    dec_rows = []; prop_rows = []; n_skipped = collections.Counter(); cl_feats = []
    for f in files:
        base = os.path.basename(f)[len('encoded_'):-4]; ident, dec = base.rsplit('_', 1); dec = int(dec)
        p = part.get(ident_scene.get(ident), 'val' if a.all_partitions else 'none')
        if not a.all_partitions and p not in parts: n_skipped['partition'] += 1; continue
        z = load_cloud(f)
        if z is None: n_skipped['unaligned'] += 1; continue
        goal = str(z['goal_category']); gi = GOAL_CATS.index(goal) if goal in GOAL_CATS else None
        if gi is None: n_skipped['category'] += 1; continue
        with torch.no_grad():
            feat = torch.from_numpy(z['feat']); P = torch.zeros(len(feat), NC) if a.oracle_semantics else torch.cat([F.softmax(head(feat[i:i + 131072].to(device).float()), -1).cpu() for i in range(0, len(feat), 131072)])
        prob = P[:, gi].numpy(); xyz = z['world_xyz'].astype(np.float32); c = z['gt_category'].astype(np.int64); tgt = z['is_target_instance'].astype(bool)
        if a.oracle_semantics: prob = (c == gi).astype(np.float32)
        lab = labels.get(f'{ident}:{dec}'); pos = set(lab['positives']) if lab else set()
        ql = z['query_locs_mtu3d']; real = z['real_obj_mask'].astype(bool); cand_c = np.stack([ql[real][:, 0], ql[real][:, 2], ql[real][:, 1]], 1) if real.any() else np.zeros((0, 3), np.float32)
        cand_h = (np.stack([ql[real][:, 3], ql[real][:, 5], ql[real][:, 4]], 1) * 0.5 + 0.15) if real.any() else np.zeros((0, 3), np.float32)
        cand_idx = np.nonzero(real)[0]
        # per-instance centroids of the goal-category instances seen so far (>= 50 points each); 'dist_target' = distance to the nearest one
        inst = z['gt_instance']; tcs = []
        if tgt.sum() >= 50:
            for iid, cnt in collections.Counter(inst[tgt].tolist()).items():
                if cnt >= 50: tcs.append(xyz[tgt & (inst == iid)].mean(0))
        tc = np.stack(tcs) if tcs else None
        rec = records.get(ident); tr = rec['decision_trace'][dec] if rec and dec < len(rec['decision_trace']) else None
        cam = z['reference_pose_c2w_opengl'][:3, 3]; floor_y = float(cam[1]) - 1.31
        drow = dict(key=f'{ident}:{dec}', identity=ident, decision=dec, partition=p, goal=goal, target_pts=int(tgt.sum()), has_label_row=lab is not None, has_true_candidate=bool(pos), n_real_candidates=int(real.sum()),
                    bare_success=(float(bool(rec['stop_called']) and float(rec['final_dtg_m']) <= 0.25) if rec else None), bare_n_decisions=(len(rec['decision_trace']) if rec else None), bare_is_object=(tr['is_object_target'] in (True, 'True') if tr else None),
                    bare_target_world=(tr['target_world'] if tr else None), props={})
        for tau in TAUS:
            ps = proposals(xyz, prob, tau, MINPTS); rows = []
            for k, idx in enumerate(ps):
                ctr = xyz[idx].mean(0); ext = xyz[idx].max(0) - xyz[idx].min(0)
                inside = np.all(np.abs(cand_c - ctr) <= cand_h, axis=1) if len(cand_c) else np.zeros(0, bool)
                dmin = float(np.linalg.norm(cand_c - ctr, axis=1).min()) if len(cand_c) else None
                r = dict(key=drow['key'], partition=p, tau=tau, k=k, n=int(len(idx)), mean_p=float(prob[idx].mean()), max_p=float(prob[idx].max()), center=ctr.tolist(), extent=ext.tolist(),
                         purity_target=float(tgt[idx].mean()), purity_goalcat=float((c[idx] == gi).mean()), unlabelled=float((c[idx] < 0).mean()),
                         dist_target=(float(np.linalg.norm(tc - ctr, axis=1).min()) if tc is not None else None), overlaps_candidate=bool(inside.any()), overlapped_candidate_is_true=bool(any(int(cand_idx[j]) in pos for j in np.nonzero(inside)[0])),
                         dist_nearest_candidate=dmin, target_seen=tc is not None, has_true_candidate=bool(pos), bare_success=drow['bare_success'])
                r['correct'] = bool(r['purity_target'] >= 0.5 or (r['dist_target'] is not None and r['dist_target'] <= 1.0))
                r['semantic_ok'] = bool(r['purity_goalcat'] >= 0.5); r['false'] = bool((not r['semantic_ok']) and r['unlabelled'] < 0.5)
                q = np.quantile(prob[idx], [0.1, 0.5, 0.9]); r['p_q10'] = float(q[0]); r['p_q50'] = float(q[1]); r['p_q90'] = float(q[2])
                r['height_bottom'] = float(xyz[idx][:, 1].min() - floor_y); r['height_top'] = float(xyz[idx][:, 1].max() - floor_y); r['height_center'] = float(ctr[1] - floor_y)
                r['dist_cam_xz'] = float(np.hypot(ctr[0] - cam[0], ctr[2] - cam[2])); r['n_hi'] = int((prob[idx] > 0.9).sum())
                if a.dump_cluster_feats: cl_feats.append(z['feat'][idx].astype(np.float32).mean(0).astype(np.float16))
                rows.append(r)
            prop_rows.extend(rows)
            top = max(rows, key=lambda r: r['mean_p']) if rows else None
            drow['props'][str(tau)] = dict(n=len(rows), det=bool(any(r['correct'] for r in rows)) if tc is not None else None, n_sem=sum(r['semantic_ok'] for r in rows), n_false=sum(r['false'] for r in rows),
                                           top_score=(top['mean_p'] if top else None), top_correct=(top['correct'] if top else None), top_semantic_ok=(top['semantic_ok'] if top else None), top_overlaps_candidate=(top['overlaps_candidate'] if top else None))
        dec_rows.append(drow)
    # ---- aggregates
    def agg(rows, tau):
        seen = [r for r in rows if r['target_pts'] >= 50]; no_true = [r for r in seen if r['has_label_row'] and not r['has_true_candidate']]; with_true = [r for r in seen if r['has_true_candidate']]
        k = str(tau); det = lambda rs: sum(bool(r['props'][k]['det']) for r in rs) / max(len(rs), 1)
        n_props = sum(r['props'][k]['n'] for r in rows); n_sem = sum(r['props'][k]['n_sem'] for r in rows); n_false = sum(r['props'][k]['n_false'] for r in rows)
        return dict(n_decisions=len(rows), n_seen=len(seen), recall_seen=det(seen), n_no_true_candidate=len(no_true), recall_no_true_candidate=det(no_true), n_with_true_candidate=len(with_true), recall_with_true_candidate=det(with_true),
                    proposals_per_decision=n_props / max(len(rows), 1), semantic_precision=n_sem / max(n_props, 1), false_per_decision=n_false / max(len(rows), 1),
                    top_correct_rate_when_seen=sum(bool(r['props'][k]['top_correct']) for r in seen if r['props'][k]['n']) / max(sum(1 for r in seen if r['props'][k]['n']), 1),
                    top_false_rate_when_unseen=sum((r['props'][k]['top_semantic_ok'] is False) for r in rows if r['target_pts'] < 50 and r['props'][k]['n']) / max(sum(1 for r in rows if r['target_pts'] < 50 and r['props'][k]['n']), 1))

    def episode_policy(rows, tau, theta):
        """first-order counterfactual on the bare trajectory: go to the top proposal at the first decision with top_score >= theta."""
        by_ep = collections.defaultdict(list)
        for r in rows: by_ep[r['identity']].append(r)
        res = dict(episodes=0, covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0)
        k = str(tau)
        for ident, rs in by_ep.items():
            rs.sort(key=lambda r: r['decision']); rec_n = rs[0]['bare_n_decisions']; succ = rs[0]['bare_success']
            if rec_n is None or succ is None: continue
            res['episodes'] += 1
            covered = len(rs) >= rec_n and all(rs[i]['decision'] == i for i in range(rec_n))
            if not covered: continue
            res['covered'] += 1; res['failures'] += int(succ < 0.5); res['successes'] += int(succ >= 0.5)
            first = next((r for r in rs if r['props'][k]['top_score'] is not None and r['props'][k]['top_score'] >= theta), None)
            if first is None: continue
            res['triggered'] += 1
            if succ < 0.5 and first['props'][k]['top_correct']: res['rescued'] += 1
            if succ >= 0.5 and not first['props'][k]['top_correct'] and first['decision'] < rec_n - 1: res['broken'] += 1
        res['net'] = res['rescued'] - res['broken']; res['net_pp_of_covered'] = 100.0 * res['net'] / max(res['covered'], 1); return res

    summary = dict(args=vars(a), skipped=dict(n_skipped), by_partition={})
    for p in sorted({r['partition'] for r in dec_rows}):
        rows = [r for r in dec_rows if r['partition'] == p]
        summary['by_partition'][p] = dict(decision_level={str(t): agg(rows, t) for t in TAUS}, episode_policy={f'{t}_{th}': episode_policy(rows, t, th) for t in TAUS for th in THETAS})
    if 'selection' in summary['by_partition'] and 'confirmation' in summary['by_partition']:
        sel = summary['by_partition']['selection']['episode_policy']; choice = max(sel, key=lambda k: (sel[k]['net'], -float(k.split('_')[1])))
        summary['selection_choice'] = dict(key=choice, selection=sel[choice], confirmation=summary['by_partition']['confirmation']['episode_policy'][choice])
    json.dump(dict(summary=summary, decision_rows=dec_rows), open(out / 'r1_proposals.json', 'w'), indent=1, default=float)
    with open(out / 'proposal_rows.jsonl', 'w') as fh:
        for r in prop_rows: fh.write(json.dumps(r, default=float) + '\n')
    if a.dump_cluster_feats: np.savez_compressed(out / 'cluster_feats.npz', feat=np.stack(cl_feats) if cl_feats else np.zeros((0, 1088), np.float16))
    for p, s in summary['by_partition'].items():
        print(f'=== {p}: decision level')
        for t, v in s['decision_level'].items(): print(' tau', t, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
        print(f'=== {p}: episode policy (rescued/broken)')
        for k, v in s['episode_policy'].items(): print(' ', k, {kk: (round(x, 2) if isinstance(x, float) else x) for kk, x in v.items()})
    if 'selection_choice' in summary: print('=== selection choice', json.dumps(summary['selection_choice']))
    print('skipped', dict(n_skipped))


if __name__ == '__main__':
    main()
