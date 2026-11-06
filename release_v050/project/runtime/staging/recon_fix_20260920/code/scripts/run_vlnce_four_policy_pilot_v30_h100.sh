#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
exp="$runtime/vlnce/nav3r_v30_20260816"
selection="$exp/val_unseen_selection60.json"
train_root="${VLNCE_V30_TRAIN_ROOT:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816}"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
task_adapter="$runtime/ptv3/vlnce_task_adapter_v31_sg3d_20260816/best_task_adapter.pt"
pilot="$exp/pilot_strict"

test -s "$selection"
test -s "$placeholder"
test -s "$task_adapter"
mkdir -p "$pilot/logs"

run_one() {
  local name="$1"
  local policy="$2"
  local adapter="$3"
  local gpu="$4"
  VLNCE_EXP_ROOT="$exp" VLNCE_SPLIT=val_unseen VLNCE_ADAPTER="$adapter" \
  VLNCE_TASK_ADAPTER="$task_adapter" \
  VLNCE_POINT_CONTROL=none \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
      run "$policy" "$gpu" 0,1 "pilot_${name}"
}

run_one baseline mtu3d_baseline "$placeholder" 3 >"$pilot/logs/baseline.log" 2>&1 &
pid0="$!"
run_one seed42 nav3r_zplusm_mtu3d "$train_root/seed42/best_adapter.pt" 4 >"$pilot/logs/seed42.log" 2>&1 &
pid1="$!"
run_one seed123 nav3r_zplusm_mtu3d "$train_root/seed123/best_adapter.pt" 5 >"$pilot/logs/seed123.log" 2>&1 &
pid2="$!"
run_one seed777 nav3r_zplusm_mtu3d "$train_root/seed777/best_adapter.pt" 6 >"$pilot/logs/seed777.log" 2>&1 &
pid3="$!"
wait "$pid0"
wait "$pid1"
wait "$pid2"
wait "$pid3"

for name in baseline seed42 seed123 seed777; do
  out="$exp/val_unseen_$([[ "$name" == baseline ]] && printf mtu3d_baseline || printf nav3r_zplusm_mtu3d)_shardpilot_${name}"
  records=("$out"/records_*.jsonl)
  if [[ ${#records[@]} -ne 1 || ! -s "${records[0]}" ]]; then
    printf 'VLN-CE %s pilot record missing or ambiguous\n' "$name" >&2
    exit 2
  fi
  policy=nav3r_zplusm_mtu3d
  if [[ "$name" == baseline ]]; then policy=mtu3d_baseline; fi
  "$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
    --selection "$selection" --record "${records[0]}" --indices 0,1 \
    --expected-policy "$policy" --expected-control-mode none \
    --output "$pilot/${name}_chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "$pilot/${name}_video_audit.json"
done

"$python" "$code/scripts/analyze_vlnce_multiseed_v30.py" \
  --selection "$selection" \
  --baseline "$exp/val_unseen_mtu3d_baseline_shardpilot_baseline" \
  --seed "42=$exp/val_unseen_nav3r_zplusm_mtu3d_shardpilot_seed42" \
  --seed "123=$exp/val_unseen_nav3r_zplusm_mtu3d_shardpilot_seed123" \
  --seed "777=$exp/val_unseen_nav3r_zplusm_mtu3d_shardpilot_seed777" \
  --indices 0,1 --bootstrap-samples 10000 \
  --output "$pilot/three_seed_pilot_analysis.json"
printf 'VLN-CE v30 four-policy two-episode pilot: PASS\n'
