#!/bin/bash
# S1 offline chain (runs after the epoch-2 encoding finishes): proposal extraction on fine-tuned features (train partitions + val36),
# strict-label verifier, deployed-threshold read-outs, E7 union read-out.  Everything is written under the S1 package.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
S=$R/publication/bare_s1_pointsem_finetune_20260921_r1; D=$R/publication/bare_r2_pointwise_semantics_20260920_r1; L=$R/publication/bare_train_semantic_labels_20260920_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
TAG=${1:-ft_e2}; HEAD=${2:-$S/runs/s1_ft_e2/best_pointsem.pt}
while [ $(ls $S/encoded_$TAG/done_*.json 2>/dev/null | wc -l) -lt 3 ] || [ ! -f $S/encoded_${TAG}_val36/done_00.json ]; do sleep 120; done
echo "$(date -u +%FT%TZ) encoding done -> analysis" >> $S/logs/chain_$TAG.log
cd $D
CUDA_VISIBLE_DEVICES=6 $PY r1_proposal_analysis_v1.py --encoded $S/encoded_$TAG --head $HEAD --labels $L/out --gt-index $L/gt_clouds/train --records-glob "$R/publication/bare_fixed_cloud_capture_20260920_r1/runs/fixedB_train_chunk*/rollout/records_*.jsonl" --out $S/runs/r1_$TAG --partitions training,selection,confirmation --dump-cluster-feats > $S/logs/r1_$TAG.log 2>&1
CUDA_VISIBLE_DEVICES=6 $PY r1_proposal_analysis_v1.py --encoded $S/encoded_${TAG}_val36 --head $HEAD --labels $L/out --gt-index $L/gt_clouds/val --records-glob "$R/publication/bare_fixed_cloud_capture_val36_20260920_r1/runs/*/rollout/records_*.jsonl" --out $S/runs/r1_${TAG}_val36 --all-partitions --e7-states $R/publication/bare_e7_understanding36_20260918_r3/replay_bare_r1/state_metrics.json --dump-cluster-feats > $S/logs/r1_${TAG}_val36.log 2>&1
CUDA_VISIBLE_DEVICES=6 $PY r1_train_verifier_v1.py --analysis $S/runs/r1_$TAG --out $S/runs/verifier_${TAG}_purity30 --tau 0.5 --label purity30 > $S/logs/verifier_${TAG}_purity30.log 2>&1
CUDA_VISIBLE_DEVICES=6 $PY r1_train_verifier_v1.py --analysis $S/runs/r1_$TAG --out $S/runs/verifier_${TAG}_lenient --tau 0.5 --label correct > $S/logs/verifier_${TAG}_lenient.log 2>&1
CUDA_VISIBLE_DEVICES=6 $PY r1_calibrate_proposals_v1.py --encoded $S/encoded_$TAG --labels $L/out --gt-index $L/gt_clouds/train --proposal-rows $S/runs/r1_$TAG/proposal_rows.jsonl --tau 0.5 --out $S/runs/verifier_${TAG}_purity30/calibration.json > $S/logs/calibration_$TAG.log 2>&1
mkdir -p $S/runs/strict_eval_$TAG
for part in selection confirmation; do for th in 0.5 0.6 0.7 0.8 0.9; do CUDA_VISIBLE_DEVICES=6 $PY r1_apply_verifier_v1.py --analysis $S/runs/r1_$TAG --verifier $S/runs/verifier_${TAG}_purity30/verifier_mlp_hand_ptv3.pt --theta $th --partition $part --label purity30 --out $S/runs/strict_eval_$TAG/${part}_t${th}.json > /dev/null 2>&1; done; done
for th in 0.5 0.6 0.7 0.8 0.9; do CUDA_VISIBLE_DEVICES=6 $PY r1_apply_verifier_v1.py --analysis $S/runs/r1_${TAG}_val36 --verifier $S/runs/verifier_${TAG}_purity30/verifier_mlp_hand_ptv3.pt --theta $th --partition val --label purity30 --out $S/runs/strict_eval_$TAG/val_t${th}.json > /dev/null 2>&1; done
for th in 0.5 0.6 0.7 0.8 0.9; do CUDA_VISIBLE_DEVICES=6 $PY r1_e7_union_v1.py --analysis $S/runs/r1_${TAG}_val36 --encoded $S/encoded_${TAG}_val36 --verifier $S/runs/verifier_${TAG}_purity30/verifier_mlp_hand_ptv3.pt --calibration $S/runs/verifier_${TAG}_purity30/calibration.json --theta $th --out $S/runs/strict_eval_$TAG/e7_union_t${th}.json > /dev/null 2>&1; done
echo "$(date -u +%FT%TZ) chain done" >> $S/logs/chain_$TAG.log
