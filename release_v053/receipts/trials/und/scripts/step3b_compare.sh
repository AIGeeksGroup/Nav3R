#!/bin/bash
. $HOME/trial/und/scripts/env.sh
OF=$ORIG/runtime/publication/bare_und_fixed_abl_ext360_20261019_r1
for pair in "$@"; do
  arm=${pair%%=*}; fz=${pair##*=}
  $MPY -B $TIN/scripts/cmp_und.py --label arm_$arm --trial-dep $FX/arms/smoke_${arm}_trialund/replay/merged/deployment.jsonl --trial-scores $FX/arms/smoke_${arm}_trialund/scores/state_scores.jsonl \
    --frozen-dep $OF/arms/$fz/replay/merged/deployment.jsonl --frozen-scores $OF/arms/$fz/scores/state_scores.jsonl --ids $A_ID,$B_ID --out $TIN/cmp_arm_$arm.json
done
