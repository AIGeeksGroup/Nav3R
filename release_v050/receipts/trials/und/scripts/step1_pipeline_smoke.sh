#!/bin/bash
# inside the sandbox: real run_pipeline.py, full panel rebuild + 3-episode smoke replay + validation
. $HOME/trial/und/scripts/env.sh
cd $PK && PYTHONDONTWRITEBYTECODE=1 $MPY -B run_pipeline.py --route ext360 --prefix trialund_ --nshards 1 --smoke-only
