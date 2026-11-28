#!/bin/bash
# host side: control arms one by one, each through the sandbox; refuses to start while GPU 5 has too little free memory
. $(dirname "$0")/env.sh
for arm in "$@"; do
  while :; do f=$(nvidia-smi --id=5 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -ge 19000 ] && break; sleep 20; done
  echo "[$(date -u +%FT%TZ)] arm $arm GPU5 free $f MiB" >> $TOUT/logs/commands.log
  bash $TOUT/scripts/run_step.sh step3_arm_$arm bash $TIN/scripts/step3_arm.sh $arm
done
echo chain_done >> $TOUT/logs/commands.log
