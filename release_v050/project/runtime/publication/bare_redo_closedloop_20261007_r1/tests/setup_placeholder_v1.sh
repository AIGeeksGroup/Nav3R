#!/bin/bash
# setup with the OLD placeholder components (smoke / code tests only), then the dry-run tests
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_20261007_r1
case "$X" in */bare_redo_closedloop_20261007_r1) ;; *) echo refusing; exit 1;; esac
cd $X
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
DRV=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
WRK=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
$WRK components_v1.py check components_OLDPLACEHOLDER.json --deep > tests/components_check_oldplaceholder_v1.json
$DRV run_redo_closedloop_v1.py setup --components components_OLDPLACEHOLDER.json --caps 10,0,10,10 ${REPLACE:-} > tests/setup_oldplaceholder_v1.log 2>&1 || { tail -30 tests/setup_oldplaceholder_v1.log; exit 1; }
tail -5 tests/setup_oldplaceholder_v1.log
$WRK tests/test_dryrun_v1.py --json tests/dryrun_result_v1.json > tests/dryrun_v1.log 2>&1; echo "dryrun rc $?"
python3 -c "import json; r=json.load(open('tests/dryrun_result_v1.json')); print('DRYRUN ok', r['ok']); [print(k, v) for k, v in r['checks'].items() if not v['ok'] or k.startswith(('worker', 'runner', 'f4', 'grep', 'scheduler'))]"
