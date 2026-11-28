#!/bin/bash
# verifier v3 step 2: waits for the rows stream (logs/rows_v3.exit), then I2 rows check, then the preregistered cross-fit run (CPU).
# Re-run on new rows: ROWS=... OUT=... ./run_v3_crossfit.sh   (OUT must be a new directory)
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
V=$R/publication/bare_redo_verifier_v3_20261008_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
ROWS=${ROWS:-$V/runs/rows_v3}
OUT=${OUT:-$V/runs/crossfit_v1}
WAIT=${WAIT:-$V/logs/$(basename $ROWS).exit}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $V
while [ ! -f "$WAIT" ]; do sleep 30; done
grep -q "rc=0" "$WAIT" || { echo "rows stream failed: $(cat $WAIT)"; exit 3; }
SHA=$(awk '$2=="PREREG_VERIFIER_V3_ZH.md"{print $1}' sha256_prereg_v3.txt)
$PY v3_rows_check.py --rows $ROWS --out $OUT.I2.json > logs/$(basename $OUT)_I2.log 2>&1
$PY -c "import json,sys; sys.exit(0 if json.load(open('$OUT.I2.json'))['I2_pass'] else 4)" || { echo "I2 failed"; exit 4; }
$PY v3_crossfit.py --rows $ROWS --out $OUT --prereg PREREG_VERIFIER_V3_ZH.md --prereg-sha256 $SHA > logs/$(basename $OUT).log 2>&1
echo "crossfit done" > logs/$(basename $OUT).exit
