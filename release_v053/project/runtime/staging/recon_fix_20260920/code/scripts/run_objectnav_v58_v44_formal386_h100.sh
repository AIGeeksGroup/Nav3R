#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/fresh_episode_formal360_v64.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
manifest="$runtime/ptv3/objectnav_v55_mtu3d_ranker_bridge_deploy_three_seed_20260817/deploy_manifest.json"
dev_gate="$runtime/objectnav_hm3d_v2/v56_v44_scene_disjoint_dev12_20260817/v57_dev12_efficacy_gate.json"
bank="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/wrong_scene_bank_safe.jsonl"
formal="${OBJECTNAV_V58_FORMAL_ROOT:-$runtime/objectnav_hm3d_v2/v64_v44_fresh_episode_formal360_20260817}"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
seeds=(42 123 777)
names=(baseline seed42 seed123 seed777)
gpus=(3 4 5 6 7)
ranges=(0-71 72-143 144-215 216-287 288-359)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)

for file in "$selection" "$partition" "$manifest" "$dev_gate" "$placeholder" "$bank"; do test -s "$file"; done
"$python" - "$dev_gate" "$partition" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"formal ObjectNav evaluation refused: {path}")
PY
mkdir -p "$formal/logs"
adapter_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter' "$manifest"; }
adapter_sha_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter_sha256' "$manifest"; }

run_shard() {
  local name="$1" range="$2" gpu="$3" shard="$4"
  local policy adapter
  if [[ "$name" == baseline ]]; then
    policy=mtu3d_baseline; adapter="$placeholder"
  else
    policy=nav3r_zplusm_mtu3d; adapter="$(adapter_for_seed "${name#seed}")"
  fi
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$formal/$name" \
  OBJECTNAV_V26_POINT_CONTROL=none \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$range" "$shard"
}

run_control_shard() {
  local control="$1" range="$2" gpu="$3" shard="$4"
  local wrong_bank=""
  if [[ "$control" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$formal/controls_seed42/$control" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$wrong_bank" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$(adapter_for_seed 42)" "$gpu" "$range" "$shard"
}

for ((start=0; start<${#names[@]}; start+=3)); do
  pids=()
  for offset in 0 1 2; do
    index=$((start + offset))
    if [[ "$index" -ge "${#names[@]}" ]]; then continue; fi
    name="${names[$index]}"
    for slot in "${!gpus[@]}"; do
      run_shard "$name" "${ranges[$slot]}" "${gpus[$slot]}" "part${slot}" \
        >"$formal/logs/${name}_part${slot}.log" 2>&1 &
      pids+=("$!")
    done
  done
  failed=0
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
  [[ "$failed" -eq 0 ]]
done

# Run the preregistered seed-42 ablation panel in batches of three conditions.
# This places three workers on each of the five allowed GPUs while preserving
# one frozen adapter and one untouched formal selection for every condition.
for ((start=0; start<${#controls[@]}; start+=3)); do
  pids=()
  for offset in 0 1 2; do
    index=$((start + offset))
    if [[ "$index" -ge "${#controls[@]}" ]]; then continue; fi
    control="${controls[$index]}"
    for slot in "${!gpus[@]}"; do
      run_control_shard \
        "$control" "${ranges[$slot]}" "${gpus[$slot]}" "part${slot}" \
        >"$formal/logs/control_${control}_part${slot}.log" 2>&1 &
      pids+=("$!")
    done
  done
  failed=0
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
  [[ "$failed" -eq 0 ]]
done

for name in "${names[@]}"; do
  mapfile -t records < <(find "$formal/$name" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 5 ]]
  if [[ "$name" == baseline ]]; then
    policy=mtu3d_baseline
    args=(
      --selection "$selection" --indices 0-359
      --expected-policy "$policy" --expected-control-mode none
      --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
      --output "$formal/${name}_chain_audit.json"
    )
  else
    policy=nav3r_zplusm_mtu3d
    args=(
      --selection "$selection" --indices 0-359
      --expected-policy "$policy" --expected-control-mode none
      --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
      --require-zplusm --expected-adapter-kind candidate_local_v44
      --expected-adapter-sha256 "$(adapter_sha_for_seed "${name#seed}")"
      --output "$formal/${name}_chain_audit.json"
    )
  fi
  video_args=()
  for record in "${records[@]}"; do
    test -s "$record"; args+=(--record "$record"); video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$formal/${name}_video_audit.json"
done

causal_args=(--correct "42=$formal/seed42")
point_analysis_args=(--correct "42=$formal/seed42")
for control in "${controls[@]}"; do
  directory="$formal/controls_seed42/$control"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 5 ]]
  args=(
    --selection "$selection" --indices 0-359
    --expected-policy nav3r_zplusm_mtu3d
    --expected-control-mode "$control"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --expected-adapter-kind candidate_local_v44
    --expected-adapter-sha256 "$(adapter_sha_for_seed 42)"
    --output "$formal/control_${control}_chain_audit.json"
  )
  if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  video_args=()
  for record in "${records[@]}"; do
    test -s "$record"
    args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$formal/control_${control}_video_audit.json"
  causal_args+=(--control "$control:42=$directory")
  point_analysis_args+=(--control "$control:42=$directory")
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$formal/baseline" \
  "${causal_args[@]}" --indices 0-359 --expected-episode-count 360 \
  --expected-seed-count 1 --minimum-changed-pair-rate 0.80 \
  --output "$formal/v64_formal360_online_causality_audit.json"

"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$formal/baseline" \
  "${point_analysis_args[@]}" --expected-seed-count 1 --indices 0-359 \
  --bootstrap-samples 100000 \
  --output "$formal/v64_formal360_control_analysis_seed42.json"

"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$formal/baseline" \
  --seed "42=$formal/seed42" --seed "123=$formal/seed123" \
  --seed "777=$formal/seed777" --indices 0-359 --bootstrap-samples 100000 \
  --output "$formal/v64_formal360_navigation_analysis.json"

"$python" "$code/scripts/gate_objectnav_v58_formal.py" \
  --analysis "$formal/v64_formal360_navigation_analysis.json" \
  --control-analysis "$formal/v64_formal360_control_analysis_seed42.json" \
  --causality-audit "$formal/v64_formal360_online_causality_audit.json" \
  --development-gate "$dev_gate" --partition-audit "$partition" \
  --output "$formal/v64_formal360_efficacy_gate.json"

printf 'ObjectNav v64 exact-episode-pristine formal360 evaluation: PASS\n'
