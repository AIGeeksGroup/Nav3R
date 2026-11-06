#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
train_root="${OBJECTNAV_V30_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v30_mtu3d_official_20260816}"
pilot="${OBJECTNAV_V30_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/pilot_candidate_local_v30_strict_20260816}"
formal="${OBJECTNAV_V30_FORMAL_ROOT:-$runtime/objectnav_hm3d_v2/formal_candidate_local_v30_all386_20260816}"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
names=(baseline seed42 seed123 seed777)
ranges=(0-76 77-153 154-230 231-307 308-385)
gpus=(3 4 5 6 7)

test -s "$selection"
test -s "$placeholder"
test -s "$pilot/baseline_chain_audit.json"
test -s "$pilot/three_seed_pilot_analysis.json"
test -s "$pilot/online_point_controls/three_seed_point_control_pilot_analysis.json"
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
  OBJECTNAV_V26_EVAL_ROOT="$formal/$name" OBJECTNAV_V26_POINT_CONTROL=none \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$range" "part${shard}"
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
  for slot in "${!gpus[@]}"; do
    candidates=("$formal/$name/part${gpus[$slot]}"/records_*.jsonl)
    if [[ ${#candidates[@]} -ne 1 || ! -s "${candidates[0]}" ]]; then
      printf 'formal record missing or ambiguous: %s part%s\n' "$name" "${gpus[$slot]}" >&2
      exit 2
    fi
    records+=(--record "${candidates[0]}")
  done
  policy=nav3r_zplusm_mtu3d
  require_zplusm=(--require-zplusm)
  if [[ "$name" == baseline ]]; then
    policy=mtu3d_baseline
    require_zplusm=()
  fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
    --selection "$selection" "${records[@]}" --expected-policy "$policy" \
    --expected-control-mode none "${require_zplusm[@]}" \
    --output "$formal/${name}_chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${records[@]}" --output "$formal/${name}_video_audit.json"
done

"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$formal/baseline" \
  --seed "42=$formal/seed42" --seed "123=$formal/seed123" \
  --seed "777=$formal/seed777" --bootstrap-samples 100000 \
  --output "$formal/formal_three_seed_analysis.json"
printf 'ObjectNav v30 baseline plus three-seed all-386 formal evaluation: PASS\n'
