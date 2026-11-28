#!/bin/bash
# copy the byte-identical files from the MAIN package (read-only there), setup with the PRODUCTION e1p1 components, dry-run
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_e1p1_20261008_r1
M=$R/publication/bare_redo_closedloop_20261007_r1
case "$X" in */bare_redo_closedloop_e1p1_20261008_r1) ;; *) echo refusing; exit 1;; esac
cd $X
for f in redo_runner_entry_v1.py p1_proposals.py mh_policy_patch.py writeoff_control.py selection1000.json navfix_expected_fp.json depthspin_validate_v1.py components_v1_1.py; do
  [ -e $f ] || cp $M/$f $f; done
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
DRV=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
WRK=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
$WRK components_e1p1_v1.py check components_e1p1.json --deep > tests/components_check_e1p1_v1.json
$WRK components_e1p1_v1.py check components_e1p1_PLACEHOLDER.json --deep > tests/components_check_e1p1_placeholder_v1.json
$DRV run_redo_closedloop_e1p1_v1.py setup --components components_e1p1.json --caps 10,0,10,10 ${REPLACE:-} > tests/setup_e1p1_v1.log 2>&1 || { tail -30 tests/setup_e1p1_v1.log; exit 1; }
$WRK tests/test_dryrun_e1p1_v1.py --json tests/dryrun_result_e1p1_v1.json > tests/dryrun_e1p1_v1.log 2>&1 || true
python3 -c "import json; r=json.load(open('tests/dryrun_result_e1p1_v1.json')); print('DRYRUN ok', r['ok'], sum(v['ok'] for v in r['checks'].values()), '/', len(r['checks'])); [print(k, str(v)[:400]) for k, v in r['checks'].items() if not v['ok'] or k.startswith(('worker', 'runner', 'grep', 'components_load'))]"
