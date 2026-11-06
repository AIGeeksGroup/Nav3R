#!/bin/bash
# inside the sandbox: real route capture scheduler, smoke mode, kind formal (full 500-step budget), 1 episode, on GPU 4
. $HOME/trial/und/scripts/env.sh
idx=$1
cd $KR && PYTHONDONTWRITEBYTECODE=1 $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices $idx --kind formal --tag trialund_cap_i${idx}_g4
