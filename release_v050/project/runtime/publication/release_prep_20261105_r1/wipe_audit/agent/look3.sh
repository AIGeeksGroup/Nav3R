#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication
cd $P/bare_redo_closedloop_e1p1_20261008_r1
sed -n 15,35p run_redo_closedloop_e1p1_v1.py
sed -n 130,200p run_redo_closedloop_e1p1_v1.py
echo ===== e5x cfg keys
python3 - <<PY
import json
d=json.load(open("$P/bare_e5x_panel66_20260919_r1/package_config.json"))
print(list(d.keys()))
for k in ("runner","worker","script","worker_script","launcher","code_root","env","cwd"):
    if k in d: print(k, str(d[k])[:400])
PY
ls -la $P/bare_e5x_panel66_20260919_r1 | head -50 | cut -c30-
