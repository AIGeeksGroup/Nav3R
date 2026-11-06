#!/bin/bash
# usage: waitstep.sh SECONDS NAME...  waits until all NAME.rc exist; prints rc + log tails
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/release_prep_20261105_r1/trial/und/scripts/env.sh
secs=$1; shift
end=$(( $(date +%s) + secs ))
while [ $(date +%s) -lt $end ]; do
  all=1
  for n in "$@"; do [ -f $TOUT/logs/$n.rc ] || all=0; done
  [ $all = 1 ] && break
  sleep 3
done
for n in "$@"; do
  if [ -f $TOUT/logs/$n.rc ]; then echo "== $n rc,seconds: $(cat $TOUT/logs/$n.rc)"; else echo "== $n RUNNING"; fi
  tail -n ${TAILN:-12} $TOUT/logs/$n.log | cut -c1-400
done
