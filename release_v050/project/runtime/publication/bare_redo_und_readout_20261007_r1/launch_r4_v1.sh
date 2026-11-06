#!/bin/bash
# Launch UND read-out R4 (v1_1) detached; exit code to logs/r4v11.exit
D=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_readout_20261007_r1
cd "$D" || exit 1
mkdir -p logs
if [ -e runs/r4_v1_1 ]; then echo "runs/r4_v1_1 exists"; exit 1; fi
(setsid nohup bash -c "cd $D && STAGE=r4 NSH=8 bash run_readout_v1_2.sh > logs/r4v11_chain.log 2>&1; echo exit=\$? > logs/r4v11.exit" < /dev/null > /dev/null 2>&1 &)
echo launched
