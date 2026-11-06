#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v154_v142_fresh66_24scene_20260819/selection.json"
controller="$runtime/ptv3/objectnav_v171_early_token_ground_fast_three_seed_controller_20260821"
aggregate="$controller/aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="$runtime/objectnav_hm3d_v2/v171_early_token_ground_fresh66_r1_20260821"
seed="$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")"
model="$runtime/ptv3/objectnav_v171_early_token_ground_fast_seed${seed}_20260821"
adapter="$model/best_adapter_v171.pt"
report="$model/training_report.json"

for file in "$selection" "$aggregate" "$task" "$adapter" "$report" "$out/preregistration.json"; do test -s "$file"; done
test "$seed" -eq 42
mapfile -t existing_gpu6 < <(find "$out/seed42_correct/gpu6" -type f -name 'records_*.jsonl' | sort)
test "${#existing_gpu6[@]}" -eq 1
test "$(wc -l <"${existing_gpu6[0]}")" -eq 6
"$python" - "$selection" "${existing_gpu6[0]}" <<'PY'
import json,sys
selection=json.load(open(sys.argv[1],encoding='utf-8'))
rows=[json.loads(x) for x in open(sys.argv[2],encoding='utf-8') if x.strip()]
expected={str(selection['episodes'][i]['identity_sha256']) for i in range(34,40)}
actual={str(row['identity_sha256']) for row in rows}
assert actual == expected, (len(actual), len(expected), actual ^ expected)
PY

run_tail() {
  local gpu="$1" indices="$2"
  local target="$out/seed42_correct/recovery_gpu${gpu}"
  test ! -e "$target"
  OBJECTNAV_V26_CODE_ROOT="$stage" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" OBJECTNAV_V171_FAST_AGGREGATE_REPORT="$aggregate" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/seed42_correct_recovery_gpu${gpu}.log" 2>&1
}

run_tail 4 40-42 & p4=$!
run_tail 5 43-45 & p5=$!
run_tail 6 46-47 & p6=$!
run_tail 7 48-49 & p7=$!
failed=0
for pid in "$p4" "$p5" "$p6" "$p7"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

mapfile -t baseline_records < <(find "$out/baseline" -type f -name 'records_*.jsonl' | sort)
mapfile -t correct_records < <(find "$out/seed42_correct" -type f -name 'records_*.jsonl' | sort)
test "$(awk 'FNR==1{n++} {rows++} END{print rows+0}' "${baseline_records[@]}")" -eq 66
test "$(awk 'FNR==1{n++} {rows++} END{print rows+0}' "${correct_records[@]}")" -eq 66

baseline_audit=(--selection "$selection" --indices 0-65 --expected-policy mtu3d_baseline \
  --expected-control-mode none --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --output "$out/baseline_chain_audit.json")
correct_audit=(--selection "$selection" --indices 0-65 --expected-policy nav3r_zplusm_mtu3d \
  --expected-control-mode none --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --require-zplusm --expected-adapter-kind candidate_local_v171 \
  --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")" \
  --output "$out/seed42_correct_chain_audit.json")
baseline_videos=()
correct_videos=()
for record in "${baseline_records[@]}"; do baseline_audit+=(--record "$record"); baseline_videos+=(--record "$record"); done
for record in "${correct_records[@]}"; do correct_audit+=(--record "$record"); correct_videos+=(--record "$record"); done
"$python" "$stage/scripts/audit_objectnav_v26_ggf_chain.py" "${baseline_audit[@]}"
"$python" "$stage/scripts/audit_objectnav_v26_ggf_chain.py" "${correct_audit[@]}"
"$python" "$stage/scripts/audit_navigation_videos_v30.py" "${baseline_videos[@]}" \
  --output "$out/baseline_video_audit.json"
"$python" "$stage/scripts/audit_navigation_videos_v30.py" "${correct_videos[@]}" \
  --output "$out/seed42_correct_video_audit.json"
"$python" "$stage/scripts/analyze_objectnav_v171_fresh66.py" \
  --root "$out" --selection "$selection" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v171 fresh66 GPU6-tail recovery and full analysis: COMPLETE\n'
