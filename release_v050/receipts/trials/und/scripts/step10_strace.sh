#!/bin/bash
# inside the sandbox: replay (mode replay) or capture (mode capture) under strace, to list every file opened outside the restored tree.
. $HOME/trial/und/scripts/env.sh
mode=$1
ST="strace --seccomp-bpf -f -qq -e trace=openat,open,execve -e status=successful -s 512"
if [ "$mode" = replay ]; then
  export CUDA_VISIBLE_DEVICES=5 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  cd $PK; mkdir -p $PK/trialund_replay_strace_r1
  $ST -o $TIN/strace_replay.raw $MPY -B replay_actual.py --route ext360 --panel $PK/panel.json --components $PUB/bare_redo_und_readout_20261007_r1/components.json \
     --out $PK/trialund_replay_strace_r1/shard00 --episodes $A_ID,$B_ID --shard 0 --nshards 1
  rc=$?; echo replay_rc=$rc
  $MPY -B $TIN/scripts/strace_summary.py $TIN/strace_replay.raw $TIN/strace_replay_summary.json
  exit $rc
fi
if [ "$mode" = capture ]; then
  cd $KR
  PYTHONDONTWRITEBYTECODE=1 $ST -o $TIN/strace_capture.raw $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices 19 --kind formal --tag trialund_cap_i19_g4
  rc=$?; echo capture_rc=$rc
  $MPY -B $TIN/scripts/strace_summary.py $TIN/strace_capture.raw $TIN/strace_capture_summary.json
  exit $rc
fi
