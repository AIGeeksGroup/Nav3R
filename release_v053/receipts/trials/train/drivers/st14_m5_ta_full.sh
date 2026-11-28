source $HOME/trial/train/drivers/common.sh
X=$PUB/bare_redo_m5select_20261007_r1
cd $X || exit 9
M=$T/runs/m5; mkdir -p $M
# m5_ta_rows_v2.py refuses --episodes with selection components, so this is its production command at full size (CPU)
CUDA_VISIBLE_DEVICES= run m5_ta_rows_full $PY m5_ta_rows_v2.py --components $X/components_NEW.json --out $M/ta_rows_full.json
$PY -c "
import json
a=json.load(open('$M/ta_rows_full.json')); b=json.load(open('$X/runs/ta_rows_v2.json'))
print(type(a).__name__, list(a)[:12] if isinstance(a,dict) else len(a))
if isinstance(a,dict):
    ks=sorted(set(a)|set(b)); print('top-level keys differing',[k for k in ks if a.get(k)!=b.get(k)])
else:
    print('equal',a==b)
"
