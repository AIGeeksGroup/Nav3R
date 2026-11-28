#!/bin/bash
# Stage A: the restored tree exactly as it came back, no workaround. Each entry point is expected to tell us what is missing.
set -u
. $HOME/trial/table2/trial_env.sh
cd $T
echo "== sandbox check: home contents"; ls -a $H
echo "== interpreter"; ls -la $PY; $PY -c "import sys,torch,numpy;print(sys.version.split()[0],torch.__version__,numpy.__version__,torch.cuda.is_available())"; echo "exit $?"
echo "== inventory"; ledger A_inventory $PY -I $T/trial_inventory.py $T/inventory.json

echo "== launch_evaluations.py (binary5 entry point)"
(cd $P && ledger A_launch_evaluations $PY launch_evaluations.py) 2>&1 | tail -n 6
echo "== compare_reproduction.py (binary5 entry point)"
(cd $P && ledger A_compare_reproduction $PY compare_reproduction.py) 2>&1 | tail -n 6
echo "== run_e4_confidence_sensitivity_h100.sh smoke (E4 entry point, traced)"
(cd $T && ledger A_run_e4_smoke bash -x $E/code/run_e4_confidence_sensitivity_h100.sh smoke) 2>&1 | tail -n 8 | cut -c1-260
echo "== preflight_evaluators.py logic: original HM3D root"
ls -la $P/training_data/processed_hm3d/ | grep -E 'scans_|^total' ; ls $P/training_data/processed_hm3d/scans_test 2>&1 | head -3
echo "== done"
