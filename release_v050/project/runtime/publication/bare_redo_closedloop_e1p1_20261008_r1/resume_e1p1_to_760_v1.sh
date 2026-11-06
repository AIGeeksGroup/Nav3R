#!/bin/bash
# Resume ONLY the e1p1 arm until >= 760 complete records (ADDENDUM_2_STOP_RULE_ZH.md), then STOP_REQUEST (drain).
# Conservative synthetic other-user seed (g4 48000: another user holds ~44 GB there now; g6/g7 15000).
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
E=$R/publication/bare_redo_closedloop_e1p1_20261008_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$E" || exit 1
[ ! -e scheduler.lock ] || { echo "lock exists"; exit 1; }
[ -e ADDENDUM_2_STOP_RULE_ZH.md ] || { echo "addendum missing"; exit 1; }
python3 - <<'EOF'
import json, time
S = 'scheduler_status.json'
now = time.time(); seed = {'4': [[now, 48000]], '5': [[now, 0]], '6': [[now, 15000]], '7': [[now, 15000]]}
d = json.load(open(S)); old = d.get('other_hist') or {}
d['other_hist'] = {g: [x for x in old.get(g, []) if now - x[0] <= 7200] + v for g, v in seed.items()}
d['resume_seed_2'] = dict(at=now, note='synthetic conservative seed g4 48000 / g6 15000 / g7 15000; resume to 760 (ADDENDUM_2)')
json.dump(d, open(S, 'w')); print('seeded', seed)
EOF
mv STOP_REQUEST "STOP_REQUEST.resumed_$(date -u +%Y%m%dT%H%M%SZ)"
export PYTHONDONTWRITEBYTECODE=1
(setsid nohup $PY run_redo_closedloop_e1p1_v1.py schedule > scheduler_resume2.log 2>&1 < /dev/null &)
# count-based auto stop (outcome-independent)
(setsid nohup bash -c '
cd '"$E"'
while true; do
  n=$(python3 -c "
import json,glob
ids=set()
for f in glob.glob(\"runs/e1p1_chunk*/rollout/records_*.jsonl\"):
    for l in open(f):
        if l.endswith(\"\\n\") and l.strip():
            r=json.loads(l)
            if r.get(\"status\")==\"complete\": ids.add(r[\"identity_sha256\"])
print(len(ids))")
  echo "$(date -u +%H:%M:%S) e1p1 complete=$n" > autostop_760.last
  if [ "$n" -ge 760 ]; then echo "count $n >= 760 at $(date -u) (ADDENDUM_2 stop rule)" > STOP_REQUEST; echo "STOP written n=$n $(date -u)" >> autostop_760.log; exit 0; fi
  sleep 120
done' < /dev/null > /dev/null 2>&1 &)
echo launched
