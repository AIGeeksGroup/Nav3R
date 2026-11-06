#!/bin/bash
# host side: start the no-network capture only when GPU 4 keeps >= 14 GiB free after a 12.5 GiB job; give up after 30 minutes.
. $(dirname "$0")/env.sh
end=$(( $(date +%s) + 1800 ))
while [ $(date +%s) -lt $end ]; do
  f=$(nvidia-smi --id=4 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  if [ "$f" -ge 27000 ]; then
    echo "[$(date -u +%FT%TZ)] nonet capture GPU4 free $f MiB" >> $TOUT/logs/commands.log
    exec bash $TOUT/scripts/run_step.sh step12_capture_nonet bash $TIN/scripts/step12_nonet.sh
  fi
  sleep 20
done
echo "[$(date -u +%FT%TZ)] nonet capture NOT started: GPU4 never had 27000 MiB free" >> $TOUT/logs/commands.log
echo "999 0" > $TOUT/logs/step12_capture_nonet.rc
