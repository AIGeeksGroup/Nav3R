#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication/bare_redo_closedloop_c1000_e1p1_20261011_r1
cd $P
echo "### run dir"; ls -la runs/e1p1_chunk0017_g4 | cut -c30- | head -30
echo "### config"; python3 - <<'PY'
import json
c=json.load(open('package_config.json'))
def show(d,pre='',depth=0):
    for k,v in d.items():
        if isinstance(v,dict) and depth<2: print(pre+k+':'); show(v,pre+'  ',depth+1)
        else:
            s=json.dumps(v)
            print(pre+k+': '+s[:190])
show(c)
PY
echo "### runner"; wc -l run_redo_closedloop_e1p1_v1.py redo_runner_entry_v1.py e1p1_worker_entry_v1.py components_e1p1_v1.py; sed -n 1,60p run_redo_closedloop_e1p1_v1.py | cut -c1-170
echo "### subprocess cmd"; grep -n 'Popen\|subprocess\|CUDA_VISIBLE\|environ\[' run_redo_closedloop_e1p1_v1.py | cut -c1-200 | head -30
echo "### tests"; ls tests | head -20
echo "### smoke log"; head -20 smoke_e1p1.log | cut -c1-200
