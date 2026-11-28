#!/bin/bash
# Smoke test of the GT replay v2 on the capture's 2-episode smoke (runs/smoke_cap_g4).  One habitat process at a time.
# usage: bash run_smoke_v2.sh <gpu 4|6|7> <export|labels|export_v1range>
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_gt_train_20261007_r1
case "$X" in */bare_redo_gt_train_20261007_r1) ;; *) echo refusing; exit 1;; esac
GPU=$1; WHAT=$2
case "$GPU" in 4|6|7) ;; *) echo "GPU must be 4, 6 or 7"; exit 1;; esac
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
G="$R/publication/bare_redo_train_capture_20261007_r1/runs/smoke_cap_g4/rollout/records_*.jsonl"
cd "$X"
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet
case "$WHAT" in
  export) exec "$PY" gt_cloud_export_v2.py --records-glob "$G" --out "$X/smoke/gt_clouds/train" --tag smoke ;;
  labels) exec "$PY" train_semantic_labels_v2.py --records-glob "$G" --out "$X/smoke/out/shard_smoke" --tag smoke ;;
  export_v1range) exec "$PY" gt_cloud_export_v2.py --records-glob "$G" --out "$X/smoke/gt_clouds_v1range/train" --tag smoke --z-min 0.52 --z-max 4.98 ;;
  *) echo "unknown $WHAT"; exit 1 ;;
esac
