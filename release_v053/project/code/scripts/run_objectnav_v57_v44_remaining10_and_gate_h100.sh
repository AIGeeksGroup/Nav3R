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
indices="2-11"
all_indices="0-11"
seeds=(42 123 777)
gpus=(3 4 5 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)

for file in \
  "$selection" "$partition" "$manifest" "$bank" "$placeholder" \
  "$dev/v56_two_scene_causality_audit.json"; do
  test -s "$file"
done
"$python" - "$dev/v56_two_scene_causality_audit.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("status") != "pass":
    raise SystemExit("remaining ten scenes refused: two-scene causal gate failed")
PY

mkdir -p "$dev/logs/remaining10"
adapter_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter' "$manifest"; }
adapter_sha_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter_sha256' "$manifest"; }

run_eval() {
  local policy="$1" adapter="$2" gpu="$3" output="$4" control="$5"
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

jobs=("baseline|||$dev/baseline/remaining10|none")
for seed in "${seeds[@]}"; do
  jobs+=("correct|$seed||$dev/correct_seed${seed}/remaining10|none")
  for control in "${controls[@]}"; do
    jobs+=("control|$seed|$control|$dev/controls/${control}_seed${seed}/remaining10|$control")
  done
done
for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=(); names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r kind seed mode output control <<<"${jobs[$((offset+slot))]}"
    if [[ "$kind" == baseline ]]; then
      policy=mtu3d_baseline; adapter="$placeholder"; name=baseline
    else
      policy=nav3r_zplusm_mtu3d; adapter="$(adapter_for_seed "$seed")"
      name="${kind}_${mode:-none}_seed${seed}"
    fi
    run_eval "$policy" "$adapter" "${gpus[$slot]}" "$output" "$control" \
      >"$dev/logs/remaining10/${name}.log" 2>&1 &
    pids+=("$!"); names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v57 remaining-ten rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_combined() {
  local directory="$1" policy="$2" control="$3" seed="${4:-}" report="$5"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 2 ]]
  args=(
    --selection "$selection" --indices "$all_indices"
    --expected-policy "$policy" --expected-control-mode "$control"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  video_args=()
  for record in "${records[@]}"; do
    test -s "$record"
    args+=(--record "$record")
    video_args+=(--record "$record")
  done
  if [[ "$policy" == nav3r_zplusm_mtu3d ]]; then
    args+=(
      --expected-adapter-kind candidate_local_v44
      --expected-adapter-sha256 "$(adapter_sha_for_seed "$seed")"
    )
    if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "${report%.json}_videos.json"
}

audit_combined "$dev/baseline" mtu3d_baseline none "" "$dev/baseline/dev12_chain_audit.json"
causal_args=(); point_analysis_args=()
for seed in "${seeds[@]}"; do
  audit_combined "$dev/correct_seed${seed}" nav3r_zplusm_mtu3d none "$seed" \
    "$dev/correct_seed${seed}/dev12_chain_audit.json"
  causal_args+=(--correct "$seed=$dev/correct_seed${seed}")
  point_analysis_args+=(--correct "$seed=$dev/correct_seed${seed}")
  for control in "${controls[@]}"; do
    directory="$dev/controls/${control}_seed${seed}"
    audit_combined "$directory" nav3r_zplusm_mtu3d "$control" "$seed" \
      "$directory/dev12_chain_audit.json"
    causal_args+=(--control "$control:$seed=$directory")
    point_analysis_args+=(--control "$control:$seed=$directory")
  done
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices "$all_indices" --expected-episode-count 12 \
  --minimum-changed-pair-rate 0.80 \
  --output "$dev/v57_dev12_online_causality_audit.json"

"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  --seed "42=$dev/correct_seed42" --seed "123=$dev/correct_seed123" \
  --seed "777=$dev/correct_seed777" --indices "$all_indices" \
  --bootstrap-samples 100000 --output "$dev/v57_dev12_navigation_analysis.json"

"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_analysis_args[@]}" \
  --indices "$all_indices" --bootstrap-samples 100000 \
  --output "$dev/v57_dev12_control_analysis.json"

"$python" "$code/scripts/gate_objectnav_v56_dev12.py" \
  --navigation-analysis "$dev/v57_dev12_navigation_analysis.json" \
  --control-analysis "$dev/v57_dev12_control_analysis.json" \
  --causality-audit "$dev/v57_dev12_online_causality_audit.json" \
  --partition-audit "$partition" --output "$dev/v57_dev12_efficacy_gate.json"

printf 'ObjectNav v57 remaining ten scenes and pre-formal efficacy gate: PASS\n'
