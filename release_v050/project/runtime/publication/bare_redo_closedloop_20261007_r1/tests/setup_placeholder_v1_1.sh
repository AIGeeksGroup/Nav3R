#!/bin/bash
# v1_1: validate the v1 smoke records with validator v1_1 (under the config they were produced with), park them, then setup v1_1 with the OLD placeholder + dry-run v1_1
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_closedloop_20261007_r1
case "$X" in */bare_redo_closedloop_20261007_r1) ;; *) echo refusing; exit 1;; esac
cd $X
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
DRV=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
WRK=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
if ls -d runs/smoke_* >/dev/null 2>&1 && [ ! -e runs_superseded_v1 ]; then
  $DRV redo_closedloop_validate_v1_1.py --smoke --json tests/smoke_validate_v1_1_on_v1_smoke.json > tests/smoke_validate_v1_1_on_v1_smoke.log 2>&1; echo "validator v1_1 on v1 smoke rc $?"
  mkdir runs_superseded_v1 && mv runs/smoke_* runs_superseded_v1/
fi
$WRK components_v1_1.py check components_OLDPLACEHOLDER.json --deep > tests/components_check_oldplaceholder_v1_1.json
$DRV run_redo_closedloop_v1_1.py setup --components components_OLDPLACEHOLDER.json --caps 10,0,10,10 --replace > tests/setup_oldplaceholder_v1_1.log 2>&1 || { tail -30 tests/setup_oldplaceholder_v1_1.log; exit 1; }
$WRK tests/test_dryrun_v1_1.py --json tests/dryrun_result_v1_1.json > tests/dryrun_v1_1.log 2>&1 || true
python3 -c "import json; r=json.load(open('tests/dryrun_result_v1_1.json')); print('DRYRUN v1_1 ok', r['ok'], sum(v['ok'] for v in r['checks'].values()), '/', len(r['checks'])); [print(k, v) for k, v in r['checks'].items() if not v['ok']]"
