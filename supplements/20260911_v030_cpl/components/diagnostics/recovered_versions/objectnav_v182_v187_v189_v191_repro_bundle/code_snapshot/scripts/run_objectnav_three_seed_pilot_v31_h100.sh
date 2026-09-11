#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
train_root="${OBJECTNAV_V31_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v31_mtu3d_official_20260816}"
baseline_root="$runtime/objectnav_hm3d_v2/pilot_candidate_local_v30_strict_20260816"
pilot="${OBJECTNAV_V31_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/pilot_candidate_local_v31_strict_20260816}"

test -s "$baseline_root/baseline_chain_audit.json"
test -s "$baseline_root/baseline_video_audit.json"
mkdir -p "$pilot/logs"

run_seed() {
  local seed="$1"
  local gpu="$2"
  local adapter="$train_root/seed${seed}/best_adapter.pt"
  test -s "$adapter"
  OBJECTNAV_V26_EVAL_ROOT="$pilot" OBJECTNAV_V26_POINT_CONTROL=none \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" 0,1 "candidate_seed${seed}"
}

run_seed 42 3 >"$pilot/logs/candidate_seed42.log" 2>&1 & p42="$!"
run_seed 123 4 >"$pilot/logs/candidate_seed123.log" 2>&1 & p123="$!"
run_seed 777 5 >"$pilot/logs/candidate_seed777.log" 2>&1 & p777="$!"
wait "$p42"; wait "$p123"; wait "$p777"

for seed in 42 123 777; do
  records=("$pilot/candidate_seed${seed}"/records_*.jsonl)
  if [[ ${#records[@]} -ne 1 || ! -s "${records[0]}" ]]; then
    printf 'v31 candidate seed %s pilot record missing or ambiguous\n' "$seed" >&2
    exit 2
  fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
    --selection "$selection" --record "${records[0]}" --indices 0,1 \
    --expected-policy nav3r_zplusm_mtu3d --expected-control-mode none \
    --require-zplusm --output "$pilot/candidate_seed${seed}_chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "$pilot/candidate_seed${seed}_video_audit.json"
done

"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$baseline_root/baseline" \
  --seed "42=$pilot/candidate_seed42" \
  --seed "123=$pilot/candidate_seed123" \
  --seed "777=$pilot/candidate_seed777" \
  --indices 0,1 --bootstrap-samples 10000 \
  --output "$pilot/three_seed_pilot_analysis.json"
printf 'ObjectNav v31 three-seed two-episode pilot: PASS\n'
