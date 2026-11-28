#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
exp="$runtime/vlnce/nav3r_v30_20260816"
selection="$exp/val_unseen_selection60.json"
train_root="${VLNCE_V30_TRAIN_ROOT:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816}"
pilot="$exp/pilot_strict"
formal="${VLNCE_V30_FORMAL_ROOT:-$exp/formal_val_unseen60}"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
names=(baseline seed42 seed123 seed777)
ranges=(0-11 12-23 24-35 36-47 48-59)
gpus=(3 4 5 6 7)

test -s "$selection"
test -s "$placeholder"
test -s "$pilot/three_seed_pilot_analysis.json"
test -s "$exp/pilot_point_controls/three_seed_point_control_pilot_analysis.json"
mkdir -p "$formal/logs"

run_one() {
  local name="$1"
  local range="$2"
  local gpu="$3"
  local shard="$3"
  local policy=nav3r_zplusm_mtu3d
  local adapter="$train_root/seed${name#seed}/best_adapter.pt"
  if [[ "$name" == baseline ]]; then
    policy=mtu3d_baseline
    adapter="$placeholder"
  fi
  test -s "$adapter"
  VLNCE_EXP_ROOT="$formal/$name" VLNCE_VAL_SELECTION="$selection" \
  VLNCE_SPLIT=val_unseen VLNCE_ADAPTER="$adapter" VLNCE_POINT_CONTROL=none \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
      run "$policy" "$gpu" "$range" "part${shard}"
}

for name in "${names[@]}"; do
  pids=()
  for slot in "${!gpus[@]}"; do
    run_one "$name" "${ranges[$slot]}" "${gpus[$slot]}" \
      >"$formal/logs/${name}_part${slot}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then failed=1; fi
  done
  [[ "$failed" -eq 0 ]]
done

for name in "${names[@]}"; do
  records=()
  policy_name=nav3r_zplusm_mtu3d
  if [[ "$name" == baseline ]]; then policy_name=mtu3d_baseline; fi
  for slot in "${!gpus[@]}"; do
    candidates=("$formal/$name/val_unseen_${policy_name}_shardpart${gpus[$slot]}"/records_*.jsonl)
    if [[ ${#candidates[@]} -ne 1 || ! -s "${candidates[0]}" ]]; then
      printf 'VLN-CE formal record missing or ambiguous: %s part%s\n' "$name" "${gpus[$slot]}" >&2
      exit 2
    fi
    records+=(--record "${candidates[0]}")
  done
  policy=nav3r_zplusm_mtu3d
  if [[ "$name" == baseline ]]; then policy=mtu3d_baseline; fi
  "$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
    --selection "$selection" "${records[@]}" --expected-policy "$policy" \
    --expected-control-mode none --output "$formal/${name}_chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${records[@]}" --output "$formal/${name}_video_audit.json"
done

"$python" "$code/scripts/analyze_vlnce_multiseed_v30.py" \
  --selection "$selection" --baseline "$formal/baseline" \
  --seed "42=$formal/seed42" --seed "123=$formal/seed123" \
  --seed "777=$formal/seed777" --bootstrap-samples 100000 \
  --output "$formal/formal_three_seed_analysis.json"
printf 'VLN-CE v30 baseline plus three-seed val_unseen-60 formal evaluation: PASS\n'
