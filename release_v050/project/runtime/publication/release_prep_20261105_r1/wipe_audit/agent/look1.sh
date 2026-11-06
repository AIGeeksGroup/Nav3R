#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication
cd $P/bare_redo_closedloop_e1p1_20261008_r1
ls -la | cut -c30-
echo ==== components; python3 -c "import json;print(json.dumps(json.load(open('components_e1p1.json')),indent=0)[:4000])"
echo ==== pkgcfg; ls package_config*; python3 - <<'PY'
import json,glob
f=sorted(glob.glob('package_config*.json'))[-1]
d=json.load(open(f))
print(f)
def w(o,p=''):
    if isinstance(o,dict):
        for k,v in o.items(): w(v,p+'/'+k)
    elif isinstance(o,list):
        if len(o)<8:
            for i,v in enumerate(o): w(v,p+'/%d'%i)
        else: print(p,'list',len(o))
    else: print(p,'=',str(o)[:170])
w(d)
PY
echo ==== runner; sed -n 1,200p run_redo_closedloop_e1p1_v1.py
