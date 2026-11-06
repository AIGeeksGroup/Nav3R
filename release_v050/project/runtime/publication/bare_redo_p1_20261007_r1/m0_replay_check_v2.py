"""build-p1 M0 replay v2 check (CPU only, read-only on the capture): replay the recorded map-merge inflow of complete episodes
with the deployed LRU policy (MapState M0 of p1v2_common, = mh_replay_v3 logic + transactional rollback) and compare the map
sha256 / step / size with the values recorded by the capture worker at EVERY decision.  Also replays the v1 logic (no
rollback handling, mh_replay_v3 semantics) in lock-step to show whether rollbacks matter.
Usage: python m0_replay_check_v2.py --run-glob 'DIR_GLOB' --out FILE.json [--limit-episodes N]
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402


class NaiveV1(C.MapState):
    """mh_replay_v3 behaviour: every recorded merge is applied, recorded steps are ignored."""
    def merge_recorded(self, recorded_step, points, colors, conf, pose):
        self.merge(points, colors, conf, pose)

    def sync_decision(self, recorded_map_step):
        pass


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run-glob', default=str(C.CAP / 'runs/cap_train_chunk*')); ap.add_argument('--out', required=True); ap.add_argument('--limit-episodes', type=int, default=0)
    a = ap.parse_args()
    files, recs = C.inflow_index(a.run_glob)
    idents = sorted(files)[:a.limit_episodes] if a.limit_episodes else sorted(files)
    rows = []; summ = dict(episodes=0, decisions=0, sha_match_v2=0, sha_match_v1=0, step_match_v2=0, count_match_v2=0, rollbacks=0, episodes_with_rollback=0, errors=[],
                           decisions_vs_head=[], records_decision_count_mismatch=0)
    t0 = time.time()
    for ident in idents:
        ff = files[ident]; rec = recs[ident]; n_dec_rec = len(rec['decision_trace'])
        if ff['n_head'] != n_dec_rec:
            summ['records_decision_count_mismatch'] += 1; summ['decisions_vs_head'].append((ident[:12], ff['n_head'], n_dec_rec))
        st = {'M0': C.MapState(C.POLICIES['M0'])}; nv = {'M0': NaiveV1(C.POLICIES['M0'])}
        summ['episodes'] += 1; err = None
        for dec in sorted(ff['inflow']):
            z = np.load(ff['inflow'][dec])
            try:
                C.apply_inflow(st, z)
            except Exception as e:
                err = f'{ident[:12]} dec {dec}: {type(e).__name__}: {e}'; summ['errors'].append(err); break
            C.apply_inflow(nv, z)
            s2 = st['M0'].sha(); s1 = nv['M0'].sha(); rsha = str(z['map_sha256'])
            row = dict(identity=ident, decision=int(dec), sha_v2=s2 == rsha, sha_v1=s1 == rsha, step_v2=st['M0'].step == int(z['map_step']), count_v2=len(st['M0'].points) == int(z['map_count']),
                       n_map=len(st['M0'].points), n_updates=int(len(z['update_steps'])), rollbacks_so_far=st['M0'].n_rollbacks)
            rows.append(row); summ['decisions'] += 1
            summ['sha_match_v2'] += row['sha_v2']; summ['sha_match_v1'] += row['sha_v1']; summ['step_match_v2'] += row['step_v2']; summ['count_match_v2'] += row['count_v2']
        summ['rollbacks'] += st['M0'].n_rollbacks; summ['episodes_with_rollback'] += int(st['M0'].n_rollbacks > 0)
        if st['M0'].rollback_log:
            summ.setdefault('rollback_examples', []).append(dict(identity=ident[:12], log=st['M0'].rollback_log[:4]))
    summ['seconds'] = round(time.time() - t0, 1); summ['run_glob'] = a.run_glob
    summ['all_sha_match_v2'] = summ['sha_match_v2'] == summ['decisions'] and not summ['errors']
    summ['mismatch_rows_v2'] = [r for r in rows if not r['sha_v2']][:20]
    json.dump(dict(summary=summ, rows=rows), open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('mismatch_rows_v2',)}, indent=1))


if __name__ == '__main__':
    main()
