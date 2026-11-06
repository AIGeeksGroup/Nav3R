#!/bin/bash
# inside the sandbox: usage step4b_compare.sh TAG FROZEN_RUN_NAME IDENTITY OUT_NAME
. $HOME/trial/und/scripts/env.sh
$MPY -B $TIN/scripts/cmp_capture.py $KR/smoke_runs/$1 $ORIG/runtime/publication/bare_und_route_ext360_20261011_r1/runs/$2 $3 $TIN/$4
