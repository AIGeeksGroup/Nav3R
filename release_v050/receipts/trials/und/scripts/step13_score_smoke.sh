#!/bin/bash
# inside the sandbox: unmodified score_actual.py on the 3-episode pipeline smoke replay (run_pipeline.py --smoke-only does not score), then compare per state
. $HOME/trial/und/scripts/env.sh
set -e
OP=$ORIG/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
cd $PK
B=$PK/trialund_replay_smoke_r1
python3 - <<PY
import json
ids=json.load(open("$PK/trialund_freeze.json"))['smoke_ids']
p=json.load(open("$PK/panel.json")); s=[x for x in p if x['identity'] in set(ids)]
json.dump(s,open("$B/sub_panel.json","w"),indent=1); print('states',len(s),'scenes',len({x['scene'] for x in s}))
open("$B/nscenes.txt","w").write(str(len({x['scene'] for x in s})))
PY
$MPY -B score_actual.py --route ext360 --panel $B/sub_panel.json --replay $B/merged --out $B/scores --expect-scenes $(cat $B/nscenes.txt) > $B/scoring.log 2>&1
$MPY -B $TIN/scripts/cmp_und.py --label smoke3_vs_frozen_full --trial-dep $B/merged/deployment.jsonl --trial-scores $B/scores/state_scores.jsonl \
  --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl --frozen-scores $OP/scores_actual_r2/state_scores.jsonl --out $TIN/cmp_smoke3_vs_frozen.json
