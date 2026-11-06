#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication/bare_redo_closedloop_c1000_e1p1_20261011_r1
cd $P
python3 - <<'PY'
import json
c=json.load(open('runs/e1p1_chunk0017_g4/launch.json'))
print(json.dumps(c,indent=0)[:3800])
PY
echo "### completion"; python3 -c "
import json;c=json.load(open('runs/e1p1_chunk0017_g4/completion.json'));print(list(c.keys())[:30]);print(json.dumps({k:c[k] for k in list(c)[:12]})[:900])"
echo "### sel"; python3 -c "
import json;c=json.load(open('selection1000.json'));print(type(c),len(c),str(c)[:400] if not isinstance(c,dict) else list(c.keys())[:12])"
echo "### scheduler launch code"; grep -n 'def launch\|def start\|cmd = \|cmd=\|env\[\|env = \|nice\|setsid\|runner\|worker_entry' run_redo_closedloop_e1p1_v1.py | cut -c1-190 | head -40
