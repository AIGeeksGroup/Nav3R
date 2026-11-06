"""PTS2 build (2026-10-08), read-only diagnostic: memory horizon of the deployed M0 map (LRU 131072 @ 0.03 m) under the redo
schedule vs PTS2, same identities.  Replays the inflow of both captures with p1v2_common.MapState('M0') (old capture: its
rollback heuristic; PTS2: committed-only inflow) and reports at every dumped decision: map size, number of distinct merge
steps still represented, share of map points merged since the previous dumped decision (= current interval, mostly the
12 spin views under PTS2), and the age (in merges) of the oldest surviving point.
Usage: m0_horizon_compare_v1.py 'PTS2_RUN_GLOB' OUT.json"""
import glob, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / 'bare_redo_p1_20261007_r1'))
import p1v2_common as C  # noqa: E402
sys.path.insert(0, str(P))
from compare_old_identity_v1 import old_record  # noqa: E402


def horizon(files):
    st = C.MapState(C.POLICIES['M0']); rows = []
    for f in files:
        with np.load(f) as z:
            start = st.step
            C.apply_inflow({'M0': st}, z)
            n = len(st.points)
            rows.append(dict(points=n, merges_total=int(st.step), distinct_steps=int(len(np.unique(st.last))) if n else 0,
                             share_current_interval=float((st.last >= start).mean()) if n else 0.0,
                             oldest_age=int(st.step - 1 - st.last.min()) if n else 0, merges_in_interval=int(st.step - start)))
    return rows


def main():
    out = []
    for run in sorted(glob.glob(sys.argv[1])):
        run = Path(run)
        for ident in sorted({Path(f).name.split('_')[1] for f in glob.glob(str(run / 'clouds/inflow_*.npz'))}):
            _, orun = old_record(ident)
            new = horizon(sorted(glob.glob(str(run / f'clouds/inflow_{ident}_*.npz'))))
            try:
                old = horizon(sorted(glob.glob(str(orun / f'clouds/inflow_{ident}_*.npz'))))
            except RuntimeError as e:  # old inflow: rollback heuristic refuses at the cap
                print('old replay skipped', ident[:10], repr(e)[:120]); continue
            out.append(dict(id=ident[:10], old=old, new=new))
    agg = {}
    for side in ('old', 'new'):
        rr = [r for e in out for r in e[side][1:]]  # skip decision 0 (initial scan only)
        agg[side] = {k: float(np.median([r[k] for r in rr])) for k in ('points', 'distinct_steps', 'share_current_interval', 'oldest_age', 'merges_in_interval')}
        agg[side]['at_cap_fraction'] = float(np.mean([r['points'] >= 131072 for r in rr]))
        agg[side]['n_decisions'] = len(rr)
    res = dict(median_over_decisions_ge1=agg, episodes=out)
    print(json.dumps(agg, indent=1))
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
