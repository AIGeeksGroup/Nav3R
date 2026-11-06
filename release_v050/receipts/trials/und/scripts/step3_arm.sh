#!/bin/bash
# inside the sandbox: real run_abl_pipeline.py --smoke (one shard, sub-panel scoring) for one arm on the 2 chosen episodes
. $HOME/trial/und/scripts/env.sh
arm=$1; shift
cd $FX && PYTHONDONTWRITEBYTECODE=1 $MPY -B run_abl_pipeline.py --arm $arm --smoke $A_ID,$B_ID --tag trialund "$@"
