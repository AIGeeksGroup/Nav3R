#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
code="$runtime/staging/v183_active_class_safe_20260823/code"
evidence="$runtime/staging/v183_active_class_safe_20260823/evidence"
staging="$runtime/staging/v189_v187_full_ablation66_20260824"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$staging/v187_identity_fresh66_selection.json"
prereg="$staging/preregistration.json"
analyzer="$staging/analyze_objectnav_v189_v187_full_ablation66.py"
main="$runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823"
coordinate="$runtime/objectnav_hm3d_v2/v187_state_synced_coordinate66_r1_20260823"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
wrong_bank="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/wrong_scene_bank_safe.jsonl"
out="${OBJECTNAV_V189_ROOT:-$runtime/objectnav_hm3d_v2/v189_v187_full_ablation66_r1_20260824}"

test ! -e "$out"
for file in "$selection" "$prereg" "$analyzer" "$main/analysis.json" \
  "$coordinate/analysis.json" "$mechanism" "$aggregate" "$task" "$adapter" \
  "$report" "$wrong_bank"; do
  test -s "$file"
done
jq -e '.schema == "nav3r-objectnav-v189-v187-full-ablation66-preregistration/v1" and .created_before_new_control_outcomes == true and .episode_count_per_condition == 66 and (.conditions | length) == 7' "$prereg" >/dev/null
jq -e '.schema == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66" and .episode_count == 66 and .selection_sha256 == "e05e36befc492b6cd872fc933b2ef2acdd448062aee9c3231038a7abc0ac5ccf"' "$selection" >/dev/null
jq -e '.schema == "nav3r-objectnav-v187-state-synced-confirmatory66-analysis/v1" and .status == "passed"' "$main/analysis.json" >/dev/null
jq -e '.schema == "nav3r-objectnav-v187-state-synced-coordinate66-analysis/v1" and .status == "passed"' "$coordinate/analysis.json" >/dev/null
test "$(sha256sum "$selection" | awk '{print $1}')" = 54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b
test "$(sha256sum "$main/analysis.json" | awk '{print $1}')" = af8829cf9cc4cba92a832b93e279c24c3bb856757f81d80f4debdcd55074d5e7
test "$(sha256sum "$coordinate/analysis.json" | awk '{print $1}')" = b5d365a1002e397c9a6dc4f61bcc7ae1aab80aa7a98f39a31beaadd0eadbf0d0
test "$(sha256sum "$wrong_bank" | awk '{print $1}')" = a19f9b51b3222684a25643fa612a8bf7936fb8956f6154777ff3ed5e7acba238
test "$(wc -l < "$wrong_bank")" -eq 6640
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 123' "$aggregate" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
"$python" - "$code" "$staging" "$prereg" <<'PY'
import hashlib, json, pathlib, sys
code = pathlib.Path(sys.argv[1])
staging = pathlib.Path(sys.argv[2])
payload = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))
for name, expected in payload["code_sha256"].items():
    path = staging / name if name.startswith("analyze_") else code / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"code SHA drift for {name}: {actual} != {expected}")
PY
"$python" -m py_compile "$analyzer"
if [[ "${OBJECTNAV_V189_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  printf 'ObjectNav v189 v187 full-ablation66 preflight: PASS\n'
  exit 0
fi

mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$prereg" "$out/preregistration.json"
sha256sum "$selection" "$prereg" "$analyzer" "$wrong_bank" > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

labels=(raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
modes=(raw_rgbd_ptv3 ptv3_backbone_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
shards=("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16" "17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33" "34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49" "50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65")

run_job() {
  local label="$1" mode="$2" gpu="$3" indices="$4"
  local target="$out/$label/gpu${gpu}_$(echo "$indices" | tr ',' '_')"
  local bank=""
  if [[ "$mode" == wrong_scene_* ]]; then bank="$wrong_bank"; fi
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL="$mode" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$bank" \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=0 \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}_gpu${gpu}_$(echo "$indices" | tr ',' '_').log" 2>&1
}

# Twenty-eight jobs are mapped to sixteen persistent slots.  Each GPU owns
# four slots, so at most four model processes share one H100.  Jobs 16-27 form
# a second wave without changing any experiment parameter.
run_slot() {
  # Interleave slots across devices so every four-shard condition has one
  # shard on each of GPU4/5/6/7 instead of confounding condition with device.
  local slot="$1" gpu=$((4 + slot % 4)) job condition shard
  for ((job=slot; job<28; job+=16)); do
    condition=$((job / 4)); shard=$((job % 4))
    run_job "${labels[$condition]}" "${modes[$condition]}" "$gpu" "${shards[$shard]}"
  done
}

pids=()
for slot in $(seq 0 15); do run_slot "$slot" & pids+=("$!"); done
printf '%s\n' "${pids[@]}" > "$out/slot_pids.txt"
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition_index in "${!labels[@]}"; do
  label="${labels[$condition_index]}"; mode="${modes[$condition_index]}"
  mapfile -t records < <(find "$out/$label" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 4
  audit_args=(--selection "$selection" --indices 0-65 --expected-control-mode "$mode" \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --expected-policy nav3r_zplusm_mtu3d \
    --expected-adapter-kind candidate_local_v182 \
    --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")" \
    --output "$out/${label}_chain_audit.json")
  if [[ "$label" != raw_rgbd ]]; then audit_args+=(--require-zplusm); fi
  video_args=()
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$out/${label}_video_audit.json"
  if [[ "$label" != raw_rgbd ]]; then
    "$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
      --record "$out/$label" --output "$out/${label}_zplusm_summary.json" \
      >"$out/${label}_zplusm_summary.stdout.json"
  fi
done

"$python" "$analyzer" \
  --main-root "$main" \
  --coordinate-root "$coordinate" \
  --control-root "$out" \
  --selection "$selection" \
  --preregistration "$prereg" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
date -Is > "$out/completed_at.txt"
printf 'ObjectNav v189 v187 full-ablation66: COMPLETE\n'
