#!/bin/bash
# inside the sandbox: published analysis on the restored per-arm scores, plus self-test and CPU tests
. $HOME/trial/und/scripts/env.sh
cd $FX
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
args=$(python3 - <<PY
import json
a=json.load(open("$ORIG/runtime/publication/bare_und_fixed_abl_ext360_20261019_r1/analysis_r1/analysis.json"))
print(' '.join(f'--arm-dir {k}={v}' for k,v in a['inputs']['arm_dirs'].items()))
PY
)
$MPY -B analyze_und_abl_fixed_v1.py --out $FX/trialund_analysis_selftest --self-test | tail -3; echo selftest_rc=${PIPESTATUS[0]}
$MPY -B analyze_und_abl_fixed_v1.py --out $FX/trialund_analysis_full $args; echo analysis_rc=$?
$MPY -B tests/test_cpu_abl.py $FX/build/trialund_cpu_tests.json --full-capture; echo cpu_tests_rc=$?
