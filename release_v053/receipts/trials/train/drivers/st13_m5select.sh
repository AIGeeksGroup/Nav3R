source $HOME/trial/train/drivers/common.sh
X=$PUB/bare_redo_m5select_20261007_r1
cd $X || exit 9
export CUDA_VISIBLE_DEVICES=5
PYN=$H/miniconda3/envs/physbench-objectnav-main/bin/python
COMP=$X/components_NEW.json
M=$T/runs/m5; mkdir -p $M
ls -la $PYN
TA=$PUB/bare_memhorizon_inflow_20261001_r1/panel_identities_ta.json
ls -la $TA
IDS=$($PY -c "
import json
d=json.load(open('$TA'))
ids=d if isinstance(d,list) else d.get('identities') or d.get('panel') or list(d.values())[0]
print(','.join(sorted(ids)[:2]))")
echo "TA sample $IDS"
# (a) the full eval on the frozen replay + frozen TA rows: should reproduce the frozen mh_eval_v2_3.json
run m5_eval_frozen_replay $PYN mh_eval_v2_3.py --components $COMP --replay-dir $X/runs/replay_v2 --ta-rows $X/runs/ta_rows_v2.json --out $M/mh_eval_repro.json
$PY -c "
import json
a=json.load(open('$M/mh_eval_repro.json')); b=json.load(open('$X/runs/mh_eval_v2_3.json'))
ks=sorted(set(a)|set(b)); diff=[k for k in ks if a.get(k)!=b.get(k)]
print('top-level keys',len(ks),'differing',diff[:20])
"
# (b) TA rows and the 12-policy replay on two TA episodes
run m5_ta_rows_sample $PY m5_ta_rows_v2.py --components $COMP --out $M/ta_rows_sample.json --episodes $IDS
run m5_replay_sample $PY m5_replay_v2.py --components $COMP --out $M/replay_sample --episodes $IDS
$PY $T/drivers/cmp_m5.py $M/replay_sample $X/runs/replay_v2
