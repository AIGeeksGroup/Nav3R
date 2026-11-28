#!/bin/bash
. $HOME/trial/und/scripts/env.sh
OP=$ORIG/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1
$MPY -B $TIN/scripts/cmp_und.py --label replay2_vs_frozen_full --trial-dep $PK/trialund_replay2_r1/merged/deployment.jsonl --trial-scores $PK/trialund_replay2_r1/scores/state_scores.jsonl \
  --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl --frozen-scores $OP/scores_actual_r2/state_scores.jsonl --out $TIN/cmp_replay2_vs_frozen.json
python3 $TIN/scripts/show.py $TIN/cmp_replay2_vs_frozen.json | cut -c1-360
