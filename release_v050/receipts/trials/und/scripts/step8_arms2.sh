#!/bin/bash
# host side: RAW arm (needs re-rendered frames) and EVERY arm, real pipelines, 2 chosen episodes
. $(dirname "$0")/env.sh
RF=$PUB/bare_und_ext360_rawframes_20261019_r1
while ! grep -q chain_done $TOUT/logs/commands.log; do sleep 10; done
while [ ! -f $TOUT/logs/step7_render_r2.rc ]; do sleep 5; done
f=$(nvidia-smi --id=5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
echo "[$(date -u +%FT%TZ)] raw arm GPU5 free $f MiB" >> $TOUT/logs/commands.log
bash $TOUT/scripts/run_step.sh step8_arm_raw bash $TIN/scripts/step3_arm.sh raw --rawframes $RF/trialund_frames_r1
bash $TOUT/scripts/run_step.sh step8_arm_every bash $TIN/scripts/step8_every.sh
echo chain2_done >> $TOUT/logs/commands.log
