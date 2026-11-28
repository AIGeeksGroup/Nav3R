#!/bin/bash
# inside the sandbox: unmodified replay_actual.py on 2 chosen episodes, then package merge/validate + unmodified score_actual.py
. $HOME/trial/und/scripts/env.sh
set -e
cd $PK
export CUDA_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p $PK/trialund_replay2_r1
$MPY -B replay_actual.py --route ext360 --panel $PK/panel.json --components $PUB/bare_redo_und_readout_20261007_r1/components.json \
   --out $PK/trialund_replay2_r1/shard00 --episodes $A_ID,$B_ID --shard 0 --nshards 1
$MPY -B $TIN/scripts/drv_merge_score.py trialund_replay2_r1 $A_ID,$B_ID $TIN/replay2_merge_validate_score.json
