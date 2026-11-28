#!/bin/bash
# One shard of the full train600 GT replay v2 (run only after the capture has finished; NOT launched by the build task).
# usage: bash run_gt_full_v2.sh <export|labels> <gpu 4|6|7> <shard> <nshards>
#   export -> gt_clouds/train/{<id>_<k>.npz, index_<ss>.jsonl, replay_audit_<ss>.jsonl, done_<ss>.json}
#   labels -> out/shard_<ss>/{labels_<ss>.jsonl, replay_audit_<ss>.jsonl, done_<ss>.json}
# Shards split by scene (k % nshards); resumable (finished episodes are skipped); any check failure aborts the shard.
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_gt_train_20261007_r1
case "$X" in */bare_redo_gt_train_20261007_r1) ;; *) echo refusing; exit 1;; esac
WHAT=$1; GPU=$2; SHARD=$3; NSHARDS=$4
case "$GPU" in 4|6|7) ;; *) echo "GPU must be 4, 6 or 7 (never 5: habitat SIGABRT)"; exit 1;; esac
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
if [ "$FREE" -lt 8192 ]; then echo "GPU $GPU has only ${FREE} MiB free (< 8192)"; exit 1; fi
SS=$(printf '%02d' "$SHARD")
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$X"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
case "$WHAT" in
  export) exec "$PY" gt_cloud_export_v2.py --out "$X/gt_clouds/train" --tag "$SS" --shard "$SHARD" --nshards "$NSHARDS" ;;
  labels) exec "$PY" train_semantic_labels_v2.py --out "$X/out/shard_$SS" --tag "$SS" --shard "$SHARD" --nshards "$NSHARDS" ;;
  *) echo "unknown $WHAT"; exit 1 ;;
esac
