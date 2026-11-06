#!/bin/bash
# inside the sandbox: same real capture of episode index 50, but with the network namespace removed (nested bwrap), to learn if it needs the network.
. $HOME/trial/und/scripts/env.sh
cd $KR
PYTHONDONTWRITEBYTECODE=1 bwrap --dev-bind / / --unshare-net --chdir $KR $HPY -B run_und_capture_v1_2.py smoke --arm und_route --gpu 4 --indices 50 --kind formal --tag trialund_cap_i50_nonet_g4
