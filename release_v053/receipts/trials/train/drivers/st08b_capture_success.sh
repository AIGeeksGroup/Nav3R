export IDX=4
bash $HOME/trial/train/drivers/st08_capture.sh
source $HOME/trial/train/drivers/common.sh
$PY -I $T/drivers/audit_capture.py $T/runs/capture_idx9 $T/runs/capture_idx4
