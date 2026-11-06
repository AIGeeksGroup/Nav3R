#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
manifest="$runtime/ptv3/objectnav_v55_mtu3d_ranker_bridge_deploy_three_seed_20260817/deploy_manifest.json"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
bank="$capture/teacher_labels_complete600.jsonl"
dev="${OBJECTNAV_V56_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v56_v44_scene_disjoint_dev12_20260817}"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
indices="0,1"
seeds=(42 123 777)
gpus=(3 4 5 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)

for file in "$selection" "$partition" "$manifest" "$bank" "$placeholder"; do
  test -s "$file"
done
"$python" - "$partition" "$manifest" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"v56 prerequisite failed: {path}")
PY

mkdir -p "$dev/logs/pilot"

adapter_for_seed() {
  jq -er --arg seed "$1" '.models[$seed].adapter' "$manifest"
}

adapter_sha_for_seed() {
  jq -er --arg seed "$1" '.models[$seed].adapter_sha256' "$manifest"
}

run_eval() {
  local policy="$1"
  local adapter="$2"
  local gpu="$3"
  local output="$4"
  local control="$5"
  local wrong_bank=""
  if [[ "$control" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  mkdir -p "$output"
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$output" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$wrong_bank" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout
}

# Baseline is deliberately staged ahead of every point arm.  Its gate is
# outcome-independent: it checks the shared controller for re-decision/GGF
# storms, actual motion, the official chain contract, and video integrity.
# A failing baseline therefore cannot launch any point-model experiment.
run_eval mtu3d_baseline "$placeholder" "${gpus[0]}" \
  "$dev/baseline/pilot" none >"$dev/logs/pilot/baseline.log" 2>&1
mapfile -t baseline_records < <(
  find "$dev/baseline/pilot" -type f -name 'records_*.jsonl' | sort
)
[[ ${#baseline_records[@]} -eq 1 && -s "${baseline_records[0]}" ]]
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${baseline_records[0]}" --indices "$indices" \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --output "$dev/baseline/pilot_chain_audit.json"
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${baseline_records[0]}" \
  --output "$dev/baseline/pilot_chain_audit_videos.json"
"$python" "$code/scripts/audit_objectnav_baseline_runtime_sanity_v65.py" \
  --record "${baseline_records[0]}" --expected-episode-count 2 \
  --output "$dev/baseline/pilot_runtime_sanity_v65.json"
touch "$dev/baseline/pilot_runtime_sanity_v65.pass"

jobs=()
for seed in "${seeds[@]}"; do
  jobs+=("correct|$seed||$dev/correct_seed${seed}/pilot|none")
  for control in "${controls[@]}"; do
    jobs+=("control|$seed|$control|$dev/controls/${control}_seed${seed}/pilot|$control")
  done
done

for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=()
  names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r kind seed mode output control <<<"${jobs[$((offset+slot))]}"
    if [[ "$kind" == baseline ]]; then
      policy=mtu3d_baseline
      adapter="$placeholder"
      name=baseline
    else
      policy=nav3r_zplusm_mtu3d
      adapter="$(adapter_for_seed "$seed")"
      name="${kind}_${mode:-none}_seed${seed}"
    fi
    run_eval "$policy" "$adapter" "${gpus[$slot]}" "$output" "$control" \
      >"$dev/logs/pilot/${name}.log" 2>&1 &
    pids+=("$!")
    names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v56 pilot rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_rollout() {
  local directory="$1"
  local policy="$2"
  local control="$3"
  local seed="${4:-}"
  local report="$5"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]
  args=(
    --selection "$selection" --record "${records[0]}" --indices "$indices"
    --expected-policy "$policy" --expected-control-mode "$control"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  if [[ "$policy" == nav3r_zplusm_mtu3d ]]; then
    args+=(
      --expected-adapter-kind candidate_local_v44
      --expected-adapter-sha256 "$(adapter_sha_for_seed "$seed")"
    )
    if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "${report%.json}_videos.json"
}

# Baseline was already fully audited before point arms were allowed to start.
causal_args=()
point_analysis_args=()
for seed in "${seeds[@]}"; do
  audit_rollout "$dev/correct_seed${seed}/pilot" nav3r_zplusm_mtu3d none "$seed" \
    "$dev/correct_seed${seed}/pilot_chain_audit.json"
  causal_args+=(--correct "$seed=$dev/correct_seed${seed}/pilot")
  point_analysis_args+=(--correct "$seed=$dev/correct_seed${seed}/pilot")
  for control in "${controls[@]}"; do
    directory="$dev/controls/${control}_seed${seed}/pilot"
    audit_rollout "$directory" nav3r_zplusm_mtu3d "$control" "$seed" \
      "$dev/controls/${control}_seed${seed}/pilot_chain_audit.json"
    causal_args+=(--control "$control:$seed=$directory")
    point_analysis_args+=(--control "$control:$seed=$directory")
  done
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline/pilot" \
  "${causal_args[@]}" --indices "$indices" \
  --output "$dev/v56_two_scene_causality_audit.json"

"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$dev/baseline/pilot" \
  --seed "42=$dev/correct_seed42/pilot" \
  --seed "123=$dev/correct_seed123/pilot" \
  --seed "777=$dev/correct_seed777/pilot" \
  --indices "$indices" --bootstrap-samples 10000 \
  --output "$dev/v56_two_scene_navigation_descriptive.json"

"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline/pilot" \
  "${point_analysis_args[@]}" \
  --indices "$indices" --bootstrap-samples 10000 \
  --output "$dev/v56_two_scene_control_descriptive.json"

printf 'ObjectNav v56 v44 full-control two-scene pilot: PASS\n'
