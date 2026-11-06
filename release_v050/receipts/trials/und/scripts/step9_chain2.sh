#!/bin/bash
# inside the sandbox: capture -> replay -> score on today's capture.  usage: step9_chain2.sh TAG ID OUT_NAME
. $HOME/trial/und/scripts/env.sh
set -e
TAG=$1; ID=$2; OUTN=$3
OP=$ORIG/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1
export CUDA_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd $PK
$MPY -B $TIN/scripts/step9_chain.py panel $TAG $ID
$MPY -B $TIN/scripts/step9_chain.py replay $TAG $ID
$MPY -B $TIN/scripts/step9_chain.py post $TAG $ID | head -1 | cut -c1-400
$MPY -B $TIN/scripts/cmp_und.py --label chain_$TAG --trial-dep $PK/trialund_chain_$TAG/merged/deployment.jsonl --trial-scores $PK/trialund_chain_$TAG/scores/state_scores.jsonl \
  --frozen-dep $OP/replay_full_r1/merged/deployment.jsonl --frozen-scores $OP/scores_actual_r2/state_scores.jsonl --out $TIN/$OUTN
python3 $TIN/scripts/show.py $TIN/$OUTN | cut -c1-300
