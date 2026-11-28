#!/bin/bash
# Stage 1: list what is needed, extract only that in one streaming pass, verify. Stops on any failure.
set -u
set -o pipefail
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full/full_env.sh
cd $T
echo "== tar sha"; cat $TF/data.sha256; echo
ledger F1_need_list $PY -I $T/build_need_list.py || { echo STOP_NEED_LIST; exit 2; }
mkdir -p $T/inputs
do_extract() { gzip -dc $TF/dl/data.tar.gz | $PY -I $T/extract_needed.py $T/need_real.txt $T/inputs $T/extract_report.json; }
ledger F2_extract do_extract || { echo STOP_EXTRACT; exit 3; }
ledger F3_verify $PY -I $T/verify_full_inputs.py || { echo STOP_VERIFY; exit 4; }
du -sh $T/inputs $T/inputs/data/*
echo "== done"
