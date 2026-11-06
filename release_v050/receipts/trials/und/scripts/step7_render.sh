#!/bin/bash
# inside the sandbox: real render_rawframes_v1.py for the 2 chosen episodes on GPU 4 (frames were deleted after the frozen RAW read-out).
# Its --out must be inside its own package, so it goes to the disposable restored tree.
. $HOME/trial/und/scripts/env.sh
RF=$PUB/bare_und_ext360_rawframes_20261019_r1
cd $RF
export CUDA_VISIBLE_DEVICES=4 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
$HPY -B render_rawframes_v1.py --out $RF/trialund_frames_r1 --ids $A_ID,$B_ID
