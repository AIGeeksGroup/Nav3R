"""Exploration anatomy of the bare MTU3D agent (offline, analysis only, no method change).

For every captured bare episode (fixed-geometry capture, decision_trace in the records) and every FRONTIER decision,
the geodesic distance (HM3D navmesh, habitat-sim PathFinder) from each frontier candidate to the nearest official goal
viewpoint of the episode's category is computed; the chosen frontier is compared with the best one (regret, rank),
and the agent's own geodesic distance-to-goal at the decision is taken from the decision cloud's reference pose.
Episodes are joined with the recall-anatomy categories (never_seen / seen_no_correct / ...) and the bare StopSR outcome.
habitat39 env, CPU.  Usage: --records-glob G --proposals r1_proposals.json --anatomy ft_e2_tau05_t09_mp30.json --out FILE [--near 3.0]
"""
import argparse, collections, glob, gzip, json, os
from pathlib import Path
import numpy as np
import habitat_sim

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']


class Scene:
    def __init__(self, scene):
        nav = glob.glob(str(R / f'objectnav_hm3d_v2/data/scene_datasets/hm3d/train/*-{scene}/{scene}.basis.navmesh'))
        self.pf = habitat_sim.PathFinder(); self.pf.load_nav_mesh(nav[0]); assert self.pf.is_loaded, scene
        content = json.loads(gzip.open(R / f'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/train/content/{scene}.json.gz', 'rt').read())
        self.views = {}
        for key, goals in content['goals_by_category'].items():
            cat = key.split('.basis.glb_', 1)[1]; pts = []
            for g in goals:
                for vp in g.get('view_points', []): pts.append(vp['agent_state']['position'])
            self.views[cat] = np.asarray(pts, np.float32)

    def snap(self, p):
        q = self.pf.snap_point(np.asarray(p, np.float32))
        return None if np.isnan(q).any() else np.asarray(q, np.float32)

    def geo(self, start, cat):
        s = self.snap(start)
        if s is None or cat not in self.views or len(self.views[cat]) == 0: return None
        sp = habitat_sim.MultiGoalShortestPath(); sp.requested_start = s; sp.requested_ends = self.views[cat]
        ok = self.pf.find_path(sp); d = float(sp.geodesic_distance)
        return d if ok and np.isfinite(d) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--records-glob', required=True); ap.add_argument('--proposals', required=True); ap.add_argument('--anatomy', default=''); ap.add_argument('--out', required=True); ap.add_argument('--near', type=float, default=3.0); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    dec_rows = json.load(open(a.proposals))['decision_rows']; ep_part = {}; ep_succ = {}
    for r in dec_rows: ep_part[r['identity']] = r['partition']; ep_succ[r['identity']] = r['bare_success']
    cats = {}
    if a.anatomy:
        an = json.load(open(a.anatomy))
        for part, v in an['partitions'].items():
            for d in v['failure_detail']: cats[d['identity']] = d['cat']
    scenes = {}; episodes = []; n = 0
    for f in sorted(glob.glob(a.records_glob)):
        for line in open(f):
            r = json.loads(line); ident = r['identity_sha256']
            if ident not in ep_part: continue
            n += 1
            if a.limit and n > a.limit: break
            scene = r['scene_id']; cat = r['object_category']
            if scene not in scenes: scenes[scene] = Scene(scene)
            S = scenes[scene]; trace = r.get('decision_trace') or []
            decs = []
            for t in trace:
                det = t.get('details') or {}
                locs = det.get('candidate_locs_habitat_world_xyz'); mask = det.get('candidate_real_object_mask')
                if locs is None or mask is None: continue
                locs = np.asarray(locs, np.float32); mask = np.asarray(mask, bool)
                fr_idx = np.where(~mask)[0]
                d_agent = None; cp = det.get('global_cloud_capture_path')
                if cp and os.path.exists(cp):
                    try: pose = np.load(cp)['reference_pose_c2w_opengl']; d_agent = S.geo(pose[:3, 3], cat)
                    except Exception: d_agent = None
                row = dict(step=t['step'], is_object=bool(det.get('is_object_decision')), n_frontiers=int(len(fr_idx)), d_agent=d_agent, capture_path=cp)
                if not det.get('is_object_decision') and len(fr_idx):
                    sel = det.get('selected_frontier_index'); dists = [S.geo(locs[i], cat) for i in fr_idx]
                    valid = [(i, d) for i, d in zip(fr_idx, dists) if d is not None]
                    if valid:
                        best_i, best_d = min(valid, key=lambda x: x[1])
                        # selected_frontier_index indexes the frontier list (0..n_frontiers-1) in MTU3D's order; map to global index
                        chosen_global = int(fr_idx[sel]) if sel is not None and 0 <= sel < len(fr_idx) else None
                        d_chosen = dict(valid).get(chosen_global) if chosen_global is not None else None
                        # cross-check with target_world (chosen target position)
                        tw = t.get('target_world'); d_tw = S.geo(tw, cat) if tw is not None else None
                        rank = None
                        if d_chosen is not None: rank = int(sum(1 for _, d in valid if d < d_chosen - 1e-6)) + 1
                        row.update(d_best=best_d, d_chosen=d_chosen, d_target_world=d_tw, regret=(d_chosen - best_d) if d_chosen is not None else None, rank_chosen=rank, n_valid=len(valid),
                                   any_near=bool(best_d <= a.near), chosen_near=bool(d_chosen is not None and d_chosen <= a.near),
                                   frontier_global_idx=[int(i) for i in fr_idx], frontier_dists=[(None if d is None else float(d)) for d in dists], frontier_locs_world=[[float(x) for x in locs[i]] for i in fr_idx],
                                   chosen_global_idx=chosen_global, selected_frontier_index=sel)
                decs.append(row)
            fr = [d for d in decs if not d['is_object'] and d.get('d_best') is not None]
            ep = dict(identity=ident, scene=scene, goal=cat, partition=ep_part[ident], bare_success=ep_succ[ident], cat=cats.get(ident, 'success' if (ep_succ[ident] or 0) >= 0.5 else 'failure_uncovered'),
                      steps=r['steps'], stop_called=r['stop_called'], final_dtg=r['final_dtg_m'], initial_dtg=r['initial_dtg_m'], n_decisions=len(trace), n_frontier_decisions=len(fr),
                      n_object_decisions=sum(1 for d in decs if d['is_object']),
                      mean_regret=float(np.mean([d['regret'] for d in fr if d['regret'] is not None])) if any(d['regret'] is not None for d in fr) else None,
                      frac_chosen_best=float(np.mean([d['rank_chosen'] == 1 for d in fr if d['rank_chosen'] is not None])) if any(d['rank_chosen'] is not None for d in fr) else None,
                      any_decision_with_near_frontier=bool(any(d['any_near'] for d in fr)), ever_chose_near=bool(any(d['chosen_near'] for d in fr)),
                      min_d_agent=min([d['d_agent'] for d in decs if d['d_agent'] is not None], default=None), last_d_agent=next((d['d_agent'] for d in reversed(decs) if d['d_agent'] is not None), None),
                      decisions=decs)
            episodes.append(ep)
            if n % 50 == 0: print('episodes', n, flush=True)
    # aggregates by category
    agg = {}
    for key in sorted(set(e['cat'] for e in episodes)):
        es = [e for e in episodes if e['cat'] == key]
        m = lambda k: float(np.mean([e[k] for e in es if e[k] is not None])) if any(e[k] is not None for e in es) else None
        agg[key] = dict(n=len(es), steps=m('steps'), stop_called=m('stop_called'), n_decisions=m('n_decisions'), n_frontier_decisions=m('n_frontier_decisions'), n_object_decisions=m('n_object_decisions'), initial_dtg=m('initial_dtg'), final_dtg=m('final_dtg'),
                        min_d_agent=m('min_d_agent'), last_d_agent=m('last_d_agent'), mean_regret=m('mean_regret'), frac_chosen_best=m('frac_chosen_best'), any_decision_with_near_frontier=m('any_decision_with_near_frontier'), ever_chose_near=m('ever_chose_near'),
                        min_d_agent_le_near=float(np.mean([(e['min_d_agent'] is not None and e['min_d_agent'] <= a.near) for e in es])))
    # decision-level: regret distribution and how often the chosen frontier is the best / near
    fr_all = [d for e in episodes for d in e['decisions'] if not d['is_object'] and d.get('regret') is not None]
    dl = dict(n_frontier_decisions=len(fr_all), regret_quantiles={str(p): float(np.quantile([d['regret'] for d in fr_all], p)) for p in (0.25, 0.5, 0.75, 0.9)} if fr_all else None,
              chosen_is_best=float(np.mean([d['rank_chosen'] == 1 for d in fr_all])) if fr_all else None, any_near=float(np.mean([d['any_near'] for d in fr_all])) if fr_all else None,
              chosen_near_given_any_near=float(np.mean([d['chosen_near'] for d in fr_all if d['any_near']])) if any(d['any_near'] for d in fr_all) else None,
              target_world_consistency=float(np.mean([abs(d['d_target_world'] - d['d_chosen']) < 0.5 for d in fr_all if d.get('d_target_world') is not None and d.get('d_chosen') is not None])) if fr_all else None)
    out = dict(args=vars(a), n_episodes=len(episodes), by_category=agg, decision_level=dl, episodes=episodes)
    json.dump(out, open(a.out, 'w'), default=float); print(json.dumps(dict(n=len(episodes), by_category=agg, decision_level=dl), default=float, indent=1))


if __name__ == '__main__':
    main()
