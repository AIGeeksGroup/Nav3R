"""build-m5 TEST (CPU, no GPU): the rollback-aware GridMapState reproduces, for ALL 12 policies of the grid, the reference
mh_replay_v3.MapState fed with the EFFECTIVE merge sequence (rolled-back merges removed), at every decision; and M0 equals
the recorded deployed map (sha / step / count).  The effective sequence is derived independently of p1v2_common: a recorded
merge is rolled back iff the next recorded merge carries the same map step, or it is the last merge before a decision whose
recorded map_step is one lower than the step after it.  M5 protection sets are exercised with a deterministic synthetic
protection update (same calls on both implementations).
Usage: t_mapstate_equiv_v1.py --run-glob G --episodes a,b --out FILE [--max-decisions N]"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import m5_common_v2 as M  # noqa: E402
import m5_mapstate_v2 as MS  # noqa: E402


def full_sha(st):
    h = hashlib.sha256(st.sha().encode())
    if getattr(st, 'coarse', None) is not None:
        for k in ('points', 'colors', 'conf', 'obs', 'last'):
            h.update(np.ascontiguousarray(st.coarse[k]).tobytes())
    h.update(json.dumps(sorted(st.protected.items())).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-glob', required=True); ap.add_argument('--episodes', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--max-decisions', type=int, default=0)
    a = ap.parse_args(); grid = M.policy_grid(); V3 = MS.V3
    recs = M.load_complete_records(a.run_glob); res = dict(episodes=[], all_equal=True, m0_all_match=True)
    for pre in a.episodes.split(','):
        ident = [i for i in recs if i.startswith(pre)]; assert len(ident) == 1, pre; ident = ident[0]
        rec, d = recs[ident]; inflow = M.decision_files(d, ident, 'inflow'); decs = sorted(inflow)[:a.max_decisions] if a.max_decisions else sorted(inflow)
        new = {p: MS.GridMapState(s) for p, s in grid.items()}; ref = {p: V3.MapState(dict(s)) for p, s in grid.items()}
        naive = V3.MapState(dict(grid['M0'])); ep_naive = 0   # negative control: old mh_replay_v3 behaviour (every recorded merge applied)
        pending = None   # (pts, cols, conf, pose, step) of the last recorded merge not yet applied to the reference
        ref_step = 0; ep = dict(identity=ident[:12], decisions=0, eq=0, m0=0, rollbacks_detected_ref=0, rollbacks_new=None, t=0.0); t0 = time.time()
        for dec in decs:
            z = np.load(inflow[dec]); steps = z['update_steps']; counts = z['update_counts']; poses = z['update_poses']
            off = np.concatenate([[0], np.cumsum(counts)])
            MS.C.apply_inflow(new, z)
            for u in range(len(steps)):
                sl = slice(int(off[u]), int(off[u + 1])); item = (z['points'][sl], z['colors'][sl], z['confidence'][sl], poses[u], int(steps[u]))
                naive.merge(*item[:4])
                if pending is not None:
                    if item[4] == pending[4]:
                        ep['rollbacks_detected_ref'] += 1   # pending merge was rolled back by the worker: drop it
                    else:
                        for st in ref.values():
                            st.merge(*pending[:4])
                pending = item
            if pending is not None:
                if int(z['map_step']) == pending[4]:
                    ep['rollbacks_detected_ref'] += 1; pending = None   # last merge rejected right before the decision
                else:
                    for st in ref.values():
                        st.merge(*pending[:4])
                    pending = None
            # deterministic synthetic protection update on both implementations (exercises M5 eviction with protected voxels)
            rng = np.random.default_rng(dec)
            for p in grid:
                if grid[p]['kind'] == 'protect' and len(new[p].points):
                    m = rng.integers(0, len(new[p].points), min(4000, len(new[p].points))); prob = rng.random(len(m)).astype(np.float32)
                    new[p].update_protection(m, prob); ref[p].update_protection(m, prob)
            ep['decisions'] += 1
            ok_all = all(full_sha(new[p]) == full_sha(ref[p]) and new[p].step == ref[p].step for p in grid)
            ep['eq'] += int(ok_all)
            m0ok = new['M0'].sha() == str(z['map_sha256']) and new['M0'].step == int(z['map_step']) and len(new['M0'].points) == int(z['map_count'])
            ep['m0'] += int(m0ok); ep_naive += int(naive.sha() == str(z['map_sha256']))
            ep['naive_v3_m0_match'] = ep_naive
            if not ok_all:
                ep.setdefault('first_diff', [p for p in grid if full_sha(new[p]) != full_sha(ref[p])])
        ep['rollbacks_new'] = {p: st.n_rollbacks for p, st in new.items()}; ep['m6_tiny_accepted'] = new['M6'].m6_tiny_accepted
        ep['n_map'] = {p: len(st.points) for p, st in new.items()}; ep['n_coarse'] = len(new['M4'].coarse['points']); ep['t'] = round(time.time() - t0, 1)
        res['episodes'].append(ep); res['all_equal'] &= ep['eq'] == ep['decisions']; res['m0_all_match'] &= ep['m0'] == ep['decisions']
        print(json.dumps(ep), flush=True)
    json.dump(res, open(a.out, 'w'), indent=1); print(json.dumps(dict(all_equal=res['all_equal'], m0_all_match=res['m0_all_match'])))


if __name__ == '__main__':
    main()
