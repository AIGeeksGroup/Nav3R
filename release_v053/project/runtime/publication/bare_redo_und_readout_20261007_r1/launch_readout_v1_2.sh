#!/bin/bash
# UND read-out v1.2 (raw MTU3D + P1 primary): r4prev -> r5 -> r6, sequential, detached.  Exit codes in logs/v12_chain.exit
D=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_readout_20261007_r1
cd "$D" || exit 1
mkdir -p logs
if [ -e runs/r4prev_v1_2 ] || [ -e runs/r5_v1_2 ] || [ -e runs/r6_v1_2 ]; then echo "v1_2 outputs exist"; exit 1; fi
(setsid nohup bash -c "cd $D && STAGE=r4prev NSH=8 bash run_readout_v1_3.sh > logs/v12_r4prev_chain.log 2>&1; a=\$?; STAGE=r5 bash run_readout_v1_3.sh > logs/v12_r5_chain.log 2>&1; b=\$?; STAGE=r6 bash run_readout_v1_3.sh > logs/v12_r6_chain.log 2>&1; c=\$?; echo r4prev=\$a r5=\$b r6=\$c > logs/v12_chain.exit" < /dev/null > /dev/null 2>&1 &)
echo launched
