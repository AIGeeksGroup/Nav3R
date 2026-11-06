#!/bin/bash
# host side: start the strace capture only when GPU 4 keeps >= 14 GiB free after a 12.5 GiB job; give up after 40 minutes.
. $(dirname "$0")/env.sh
end=$(( $(date +%s) + 2400 ))
while [ $(date +%s) -lt $end ]; do
  f=$(nvidia-smi --id=4 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$f" -ge 27000 ]; then
    echo "[$(date -u +%FT%TZ)] strace capture GPU4 free $f MiB" >> $TOUT/logs/commands.log
    exec bash $TOUT/scripts/run_step.sh step10_capture_strace bash $TIN/scripts/step10_strace.sh capture
  fi
  sleep 20
done
echo "[$(date -u +%FT%TZ)] strace capture NOT started: GPU4 never had 27000 MiB free" >> $TOUT/logs/commands.log
echo "999 0" > $TOUT/logs/step10_capture_strace.rc
