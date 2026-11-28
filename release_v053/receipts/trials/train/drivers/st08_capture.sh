source $HOME/trial/train/drivers/common.sh
IDX=${IDX:-9}
OUTD=$T/runs/capture_idx$IDX
IDENT=$($PY -c "import json;print(json.load(open('$PUB/bare_redo_train_capture_20261007_r1/selection_train600.json'))['episodes'][$IDX]['identity_sha256'])")
cd $T
run capture_idx$IDX $PY -I $T/drivers/capture_one.py $OUTD $IDX 4
$PY -I $T/drivers/cmp_capture.py $OUTD $IDENT > $T/runs/cmp_capture_idx$IDX.json; cat $T/runs/cmp_capture_idx$IDX.json | head -c 6000
