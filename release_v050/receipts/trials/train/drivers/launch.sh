#!/bin/bash
# host side: launch one stage detached, through the sandbox runner.   bash launch.sh STAGE
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime/publication/release_prep_20261105_r1
st=$1
(setsid nohup bash -c "bash $R/restore_test/sbx.sh bash $H/trial/train/drivers/$st.sh; echo FINISHED rc=\$?" </dev/null > $R/trial/train/logs/$st.out 2>&1 &)
echo launched $st
