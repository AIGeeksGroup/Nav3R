#!/bin/bash
# wait for scheduler v1 to finish draining (lock removed), seed the other-user peak history, start scheduler v2
cd /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_depthspin_rerun_20261006_r1
while [ -f scheduler.lock ]; do sleep 20; done
cp scheduler_status.json scheduler_status_v1_final.json
/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python -c "
import json
s = json.load(open('scheduler_status.json')); seed = json.load(open('scheduler_status_v2_seed.json'))
s['other_hist'] = seed['other_hist']; json.dump(s, open('scheduler_status.json', 'w'), indent=1)
print('seeded', {k: v for k, v in s['other_hist'].items()})"
exec /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python run_depthspin_v2.py schedule --arms E1,head_q_dec,p3mh_M5t09 > scheduler_v2.log 2>&1
