#!/bin/bash
# inside the sandbox: unmodified score_actual.py over the whole frozen replay from the restored tree (CPU, all 2040 states)
. $HOME/trial/und/scripts/env.sh
cd $PK && OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 $MPY -B score_actual.py --route ext360 --panel $PK/panel.json --replay $PK/replay_full_r1/merged --out $PK/trialund_rescore_full_r1 --expect-scenes 36 --skip-point-sets
