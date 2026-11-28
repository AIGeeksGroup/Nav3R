"""PTS2 M0 replay check (CPU, read-only): replay the COMMITTED inflow of PTS2 capture episodes with the deployed LRU policy
(MapState M0 of bare_redo_p1_20261007_r1/p1v2_common.py, imported read-only, no bytecode written) and compare map sha256 /
step / size with the values recorded by the worker at EVERY dumped decision.  With the P-TX inflow (committed merges only)
no rollback may be needed (rollbacks counted; > 0 = error) and the rolled-back merges of the sidecars are reported.
Usage: m0_replay_check_pts2_v1.py RUN_GLOB [--json out]"""
import glob, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / 'bare_redo_p1_20261007_r1'))
import p1v2_common as C  # noqa: E402


def main():
    runs = sorted(glob.glob(sys.argv[1]))
    out = dict(episodes=0, decisions=0, sha_match=0, step_match=0, count_match=0, rollbacks=0, sidecar_rolled_back_merges=0, merges=0, errors=[], per_episode=[])
    for run in runs:
        run = Path(run)
        ids = sorted({Path(f).name.split('_')[1] for f in glob.glob(str(run / 'clouds/inflow_*.npz'))})
        for ident in ids:
            st = C.MapState(C.POLICIES['M0']); n_dec = n_ok = 0
            for f in sorted(glob.glob(str(run / f'clouds/inflow_{ident}_*.npz'))):
                with np.load(f) as z:
                    try:
                        C.apply_inflow({'M0': st}, z)
                    except Exception as e:  # noqa
                        out['errors'].append(dict(file=Path(f).name, error=repr(e)[:200])); break
                    out['merges'] += int(len(z['update_steps']))
                    ok_sha = st.sha() == str(z['map_sha256']); ok_step = st.step == int(z['map_step']); ok_cnt = len(st.points) == int(z['map_count'])
                with np.load(str(f).replace('inflow_', 'inflowtx_', 1)) as tx:
                    out['sidecar_rolled_back_merges'] += int(len(tx['rb_steps']))
                out['decisions'] += 1; n_dec += 1
                out['sha_match'] += ok_sha; out['step_match'] += ok_step; out['count_match'] += ok_cnt; n_ok += ok_sha
                if not ok_sha and len(out['errors']) < 20:
                    out['errors'].append(dict(file=Path(f).name, sha=ok_sha, step=[st.step, int(z['map_step'])], count=[len(st.points), int(z['map_count'])]))
            out['rollbacks'] += st.n_rollbacks; out['episodes'] += 1
            out['per_episode'].append(dict(id=ident[:16], decisions=n_dec, sha_ok=n_ok, merges=st.n_merges, final_points=int(len(st.points))))
    out['ok'] = bool(out['decisions'] and out['sha_match'] == out['decisions'] == out['step_match'] == out['count_match'] and out['rollbacks'] == 0 and not out['errors'])
    print(json.dumps(out, indent=1))
    if '--json' in sys.argv:
        Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
