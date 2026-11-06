#!/bin/bash
# usage: run_step.sh NAME COMMAND...   runs COMMAND inside sbx.sh, records exit code and wall time in logs/NAME.{log,rc}
. $(dirname "$0")/env.sh
name=$1; shift
mkdir -p $TOUT/logs
t0=$(date +%s)
echo "[$(date -u +%FT%TZ)] START $name: $*" >> $TOUT/logs/commands.log
bash $R/restore_test/sbx.sh "$@" > $TOUT/logs/$name.log 2>&1
rc=$?
t1=$(date +%s)
echo "[$(date -u +%FT%TZ)] END $name rc=$rc seconds=$((t1-t0))" >> $TOUT/logs/commands.log
echo "$rc $((t1-t0))" > $TOUT/logs/$name.rc
exit $rc
