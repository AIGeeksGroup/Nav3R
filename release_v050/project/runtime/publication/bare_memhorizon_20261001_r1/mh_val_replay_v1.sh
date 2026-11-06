#!/bin/bash
# Single val look (PREREG_MEMHORIZON_ZH.md): after the val inflow capture completes, replay ONLY M0 and the selected policy
# M5t09 on E7X (144) and val-36 (36) episodes with their own GT roots, then the aligned read-out mh_val_eval_v1.py.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication; A=$P/bare_memhorizon_20261001_r1; V=$P/bare_memhorizon_inflow_val_20261001_r1; PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> $A/logs/val_replay_v1.log; }
log "waiting for the val capture"
until python3 -c "import json,sys; s=json.load(open('$V/scheduler_status.json')); sys.exit(0 if s['status']!='running' else 1)"; do sleep 120; done
st=$(python3 -c "import json; s=json.load(open('$V/scheduler_status.json')); print(s['status'], s.get('completed'))"); log "capture: $st"
E7X=$(python3 -c "import json; print(','.join(json.load(open('$P/bare_e7x_capture_lru_20260929_r1/package_config.json'))['panel_identities']))")
V36=$(python3 -c "import json; print(','.join(json.load(open('$P/bare_memfix_capture_val36_20260921_r1/package_config.json'))['panel_identities']))")
cd $A
for i in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 $PY mh_replay_v3.py --shard $i --nshards 6 --policies M0,M5t09 --episodes $E7X --inflow-glob "$V/runs/inflow_val_chunk*/clouds" --gt-root $P/bare_paper_metrics_20260929_r1/e7x_gt_clouds_val --out runs/replay_val_e7x >> logs/val_replay_e7x_$i.log 2>&1 &
done
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 $PY mh_replay_v3.py --shard $i --nshards 2 --policies M0,M5t09 --episodes $V36 --inflow-glob "$V/runs/inflow_val_chunk*/clouds" --gt-root $P/bare_train_semantic_labels_20260920_r1/gt_clouds/val --out runs/replay_val_v36 >> logs/val_replay_v36_$i.log 2>&1 &
done
wait
log "replay done"
$PY mh_val_eval_v1.py M5t09 > logs/mh_val_eval_v1.log 2>&1
log "val read-out done"
