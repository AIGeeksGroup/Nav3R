#!/bin/bash
# inside the sandbox: capture -> replay -> score on today's capture of episode B
. $HOME/trial/und/scripts/env.sh
set -e
TAG=trialund_cap_i50_g4
OP=$ORIG/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1
export CUDA_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $PK
$MPY -B $TIN/scripts/step9_chain.py panel $TAG $B_ID
$MPY -B $TIN/scripts/step9_chain.py replay $TAG $B_ID
$MPY -B $TIN/scripts/step9_chain.py post $TAG $B_ID | tail -n +1 | head -3 | cut -c1-600
echo chain_scoring_done
$MPY -B $TIN/scripts/cmp_und.py --label chain_capture_replay_score_vs_frozen --trial-dep $PK/trialund_chain_$TAG/merged/deployment.jsonl --trial-scores $PK/trialund_chain_$TAG/scores/state_scores.jsonl \
  --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl --frozen-scores $OP/scores_actual_r2/state_scores.jsonl --out $TIN/cmp_chain_vs_frozen.json
python3 $TIN/scripts/show.py $TIN/cmp_chain_vs_frozen.json | cut -c1-330
