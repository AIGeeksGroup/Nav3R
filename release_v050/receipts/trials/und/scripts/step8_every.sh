#!/bin/bash
# inside the sandbox: real run_abl_pipeline_v1_2.py --smoke for the EVERY arm on the 2 chosen episodes
. $HOME/trial/und/scripts/env.sh
cd $FX && PYTHONDONTWRITEBYTECODE=1 $MPY -B run_abl_pipeline_v1_2.py --arm every --smoke $A_ID,$B_ID --tag trialund
