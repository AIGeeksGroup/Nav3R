#!/usr/bin/env bash
set -euo pipefail

wait_pid="${1:?usage: collect_and_train_vlnce_v61_after_objectnav_h100.sh WAIT_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
exp="$runtime/vlnce/nav3r_v61_instruction_fusion_20260817"
capture="$exp/train_capture"
mkdir -p "$exp/logs" "$capture"

while kill -0 "$wait_pid" 2>/dev/null; do
  printf '%s waiting_for_objectnav_pipeline pid=%s\n' "$(date -Is)" "$wait_pid"
  sleep 60
done

VLNCE_EXP_ROOT="$exp" bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
  select-train >"$exp/logs/select_train.log" 2>&1
bash "$code/scripts/smoke_vlnce_v61_train_capture_h100.sh" \
  >"$exp/logs/smoke2.log" 2>&1

range_csv() { seq -s, "$1" "$2"; }
pids=()
for shard in $(seq 0 4); do
  begin=$((shard * 36)); end=$((begin + 35)); gpu=$((3 + shard))
  VLNCE_EXP_ROOT="$exp" VLNCE_SPLIT=train \
  VLNCE_CAPTURE_TRAINING_ROOT="$capture" \
  VLNCE_DISABLE_TASK_ADAPTER=1 VLNCE_TRAIN_MAX_SHARD=4 \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" run mtu3d_baseline \
      "$gpu" "$(range_csv "$begin" "$end")" "$shard" \
      >"$exp/logs/train_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failure=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failure=1; fi
done
if [[ "$failure" -ne 0 ]]; then
  printf 'VLN-CE v61 train collection failed\n' >&2
  exit 2
fi
VLNCE_EXP_ROOT="$exp" VLNCE_V30_CAPTURE_ROOT="$capture" \
  bash "$code/scripts/postprocess_vlnce_candidate_v30_h100.sh" \
    >"$exp/logs/postprocess.log" 2>&1
touch "$exp/collection_and_audits.pass"
bash "$code/scripts/launch_vlnce_v59_v60_oof5_h100.sh" \
  >"$exp/logs/v59_v60_oof.log" 2>&1
touch "$exp/v59_v60_oof.pass"
bash "$code/scripts/launch_vlnce_v62_deploy_three_seed_h100.sh" \
  >"$exp/logs/v62_deploy.log" 2>&1
touch "$exp/v62_deploy.pass"
bash "$code/scripts/run_vlnce_v63_pilot_dev_formal_h100.sh" \
  >"$exp/logs/v63_evaluation.log" 2>&1
touch "$exp/v63_evaluation.pass"
