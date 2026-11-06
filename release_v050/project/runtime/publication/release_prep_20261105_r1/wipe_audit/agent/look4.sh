#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
cd $R/staging/memory_fix_20260921/code
cat scripts/run_objectnav_v26_eval_h100.sh
echo =========== env_strip
grep -n "ENV_STRIP\|EXEC_OLD\|EXEC_NEW" $R/publication/bare_redo_closedloop_e1p1_20261008_r1/run_redo_closedloop_e1p1_v1.py | head
