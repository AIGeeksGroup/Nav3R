#!/usr/bin/env bash
# PTS2 build (2026-10-08): all smoke checks on the smoke shards a-d (read-only on the redo package).
# Usage: bash smoke_report_v1.sh
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_train_capture_pts2_20261008_r1
case "$X" in */bare_redo_train_capture_pts2_20261008_r1) ;; *) echo refusing; exit 1;; esac
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$X"
G='runs/smoke_cap_pts2_g[67]_[abcd]'
"$PY" run_pts2_capture_v1.py audit
"$PY" pts2_capture_validate_v1.py "$G" --deep 200 --json analysis/smoke_all_validate_v1.json > analysis/smoke_all_validate_v1.log 2>&1 && echo validate_ok || echo validate_FAIL
"$PY" pts2_capture_validate_v1.py 'runs/smoke_cap_pts2_g[67]_[cd]' --deep 200 --json analysis/smoke_cd_validate_v1.json > analysis/smoke_cd_validate_v1.log 2>&1 && echo validate_cd_ok || echo validate_cd_FAIL
"$PY" compare_old_identity_v1.py "$G/rollout/records_*.jsonl" --json analysis/smoke_all_identity_v1.json > /dev/null && echo identity_ok || echo identity_FAIL
"$PY" m0_replay_check_pts2_v1.py "$G" --json analysis/smoke_all_m0_replay_v1.json > /dev/null && echo m0_ok || echo m0_FAIL
"$PY" - <<'PY'
import glob, json, os
from compare_old_identity_v1 import old_record
d = json.load(open('analysis/smoke_all_identity_v1.json'))
m = json.load(open('analysis/smoke_all_m0_replay_v1.json'))
v = json.load(open('analysis/smoke_all_validate_v1.json'))
rows = []
for r in d['rows']:
    ident = None
    for f in glob.glob('runs/smoke_cap_pts2_g*/clouds/head_%s*_0000.npz' % r['identity']):
        ident = os.path.basename(f)[5:69]; run = f.split('/')[1]
    o, orun = old_record(ident)
    sz = lambda pat: sum(os.path.getsize(p) for p in glob.glob(pat))
    new_in = sz(f'runs/{run}/clouds/inflow_{ident}_*.npz'); new_tx = sz(f'runs/{run}/clouds/inflowtx_{ident}_*.npz')
    old_in = sz(f'{orun}/clouds/inflow_{ident}_*.npz')
    rows.append(dict(id=r['identity'][:10], run=run, traj=r['trajectory_identical'], tgt=r['target_max_abs_diff'], argmax=f"{r['heads']['argmax_equal']}/{r['heads']['heads_compared']}",
                     glogit=r['heads']['max_abs_diff'].get('baseline_ground_logits'), qloc=r['heads']['max_abs_diff'].get('query_locs_mtu3d'),
                     steps=r['new']['steps'], dec=r['new']['decisions'], merges_old=r['old']['successful'], merges_new=r['new']['successful'],
                     rt_old=round(r['old']['runtime_s']), rt_new=round(r['new']['runtime_s']), inflow_old_mb=round(old_in / 1e6, 2), inflow_new_mb=round(new_in / 1e6, 2), tx_kb=round(new_tx / 1e3)))
for x in rows:
    print(json.dumps(x))
print('identity', d['n'], d['trajectory_identical'], 'm0', m['decisions'], m['sha_match'], m['rollbacks'], m['merges'], 'validate_ok', v['ok'], v['checks'])
print('inflow total old/new MB', round(sum(x['inflow_old_mb'] for x in rows), 1), round(sum(x['inflow_new_mb'] for x in rows), 1),
      'runtime old/new s', sum(x['rt_old'] for x in rows), sum(x['rt_new'] for x in rows))
json.dump(rows, open('analysis/smoke_all_summary_v1.json', 'w'), indent=1)
PY
find "$R/publication/bare_redo_train_capture_20261007_r1" -newermt '-90 minutes' | head -3
echo report_done
