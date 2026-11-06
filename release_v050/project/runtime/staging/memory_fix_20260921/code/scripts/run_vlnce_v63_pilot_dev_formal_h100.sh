#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
main_exp="$runtime/vlnce/nav3r_v61_instruction_fusion_20260817"
eval_root="$main_exp/eval_v63"
seeds=(42 123 777)
controls=(candidate_binding_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3 ptv3_backbone_zero zero_point_evidence semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3)
conditions=(baseline)
for seed in "${seeds[@]}"; do
  conditions+=("correct_${seed}")
  for control in "${controls[@]}"; do conditions+=("${control}_${seed}"); done
done
mkdir -p "$eval_root/logs"

VLNCE_EXP_ROOT="$main_exp" bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
  select-dev >"$eval_root/logs/select_dev.log" 2>&1
dev_selection="$main_exp/val_seen_selection12.json"
test -s "$dev_selection"

run_panel() {
  local role="$1"; local split="$2"; local indices="$3"; local shard="$4"
  local pids=(); local names=(); local slot=0; local failure=0
  mkdir -p "$eval_root/$role"
  for name in "${conditions[@]}"; do
    output="$eval_root/$role/$name"; mkdir -p "$output"
    bash "$code/scripts/run_vlnce_v63_condition_h100.sh" \
      "$name" "$((3 + slot))" "$indices" "$shard" "$split" "$output" \
      >"$eval_root/logs/${role}_${name}_${shard}.log" 2>&1 &
    pids+=("$!"); names+=("$name"); slot=$((slot + 1))
    if [[ "$slot" -eq 5 ]]; then
      for pid in "${pids[@]}"; do if ! wait "$pid"; then failure=1; fi; done
      pids=(); names=(); slot=0
      [[ "$failure" -eq 0 ]]
    fi
  done
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failure=1; fi; done
  [[ "$failure" -eq 0 ]]
}

records_args() {
  local path="$1"
  find "$path" -type f -name 'records_*.jsonl' -print0 | sort -z | \
    while IFS= read -r -d '' value; do printf '%s\0%s\0' --record "$value"; done
}

audit_panel() {
  local role="$1"; local selection="$2"; local indices="$3"
  local causal_args=()
  for name in "${conditions[@]}"; do
    path="$eval_root/$role/$name"
    mapfile -d '' record_args < <(records_args "$path")
    [[ "${#record_args[@]}" -ge 2 ]]
    policy=nav3r_zplusm_mtu3d; control="${name%_${name##*_}}"
    if [[ "$name" == baseline ]]; then policy=mtu3d_baseline; control=none; fi
    if [[ "$name" == correct_* ]]; then control=none; fi
    "$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
      --selection "$selection" "${record_args[@]}" --indices "$indices" \
      --expected-policy "$policy" --expected-control-mode "$control" \
      --expected-zplusm-rejection-state-policy \
        reset_before_rotation_after_rejection \
      --output "$path/chain_audit.json"
    "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      "${record_args[@]}" --output "$path/video_audit.json"
    causal_args+=(--group "$name=$path")
  done
  "$python" "$code/scripts/audit_vlnce_v63_causality_and_gate.py" \
    --selection "$selection" --indices "$indices" --role "$role" \
    "${causal_args[@]}" --output "$eval_root/$role/causality_and_gate.json"
}

run_panel pilot2 val_seen 0,1 pilot2
audit_panel pilot2 "$dev_selection" 0,1
run_panel dev12 val_seen 2-11 remaining10

# The dev audit combines the already-approved pilot records with the remaining
# ten episodes, preserving the user's requested 2 + 10 progression.
for name in "${conditions[@]}"; do
  mkdir -p "$eval_root/dev12/$name"
  while IFS= read -r value; do
    cp "$value" "$eval_root/dev12/$name/pilot2_$(basename "$value")"
  done < <(find "$eval_root/pilot2/$name" -type f -name 'records_*.jsonl' | sort)
done
audit_panel dev12 "$dev_selection" 0-11

# Formal val_unseen is not read until the complete val_seen development gate
# above passes.  Only baseline and the three fixed deploy seeds are evaluated.
VLNCE_EXP_ROOT="$main_exp" bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
  select-val >"$eval_root/logs/select_formal.log" 2>&1
formal_selection="$main_exp/val_unseen_selection60.json"
test -s "$formal_selection"
"$python" - "$dev_selection" "$formal_selection" <<'PY'
import json, sys
def rows(path):
    value=json.load(open(path, encoding='utf-8'))
    return value.get('episodes') or value.get('selected') or value.get('selection')
dev={str(r['scene_id']) for r in rows(sys.argv[1])}
formal={str(r['scene_id']) for r in rows(sys.argv[2])}
if dev & formal:
    raise SystemExit(f'VLN dev/formal scene overlap: {sorted(dev & formal)}')
PY

formal_primary_conditions=(baseline correct_42 correct_123 correct_777)
formal_control_conditions=()
for control in "${controls[@]}"; do
  formal_control_conditions+=("${control}_42")
done
formal_conditions=("${formal_primary_conditions[@]}" "${formal_control_conditions[@]}")
ranges=(0-11 12-23 24-35 36-47 48-59)
mkdir -p "$eval_root/formal"
for ((start=0; start<${#formal_primary_conditions[@]}; start+=3)); do
  pids=(); failure=0
  for offset in 0 1 2; do
    index=$((start + offset))
    if [[ "$index" -ge "${#formal_primary_conditions[@]}" ]]; then continue; fi
    name="${formal_primary_conditions[$index]}"
    output="$eval_root/formal/$name"; mkdir -p "$output"
    for slot in $(seq 0 4); do
      bash "$code/scripts/run_vlnce_v63_condition_h100.sh" \
        "$name" "$((3 + slot))" "${ranges[$slot]}" "part${slot}" \
        val_unseen "$output" \
        >"$eval_root/logs/formal_${name}_part${slot}.log" 2>&1 &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failure=1; fi; done
  [[ "$failure" -eq 0 ]]
done

# The formal ablation panel is fixed to seed 42.  Run three conditions at a
# time so each allowed GPU hosts three independent 12-episode shards.
for ((start=0; start<${#formal_control_conditions[@]}; start+=3)); do
  pids=(); failure=0
  for offset in 0 1 2; do
    index=$((start + offset))
    if [[ "$index" -ge "${#formal_control_conditions[@]}" ]]; then continue; fi
    name="${formal_control_conditions[$index]}"
    output="$eval_root/formal/$name"; mkdir -p "$output"
    for slot in $(seq 0 4); do
      bash "$code/scripts/run_vlnce_v63_condition_h100.sh" \
        "$name" "$((3 + slot))" "${ranges[$slot]}" "part${slot}" \
        val_unseen "$output" \
        >"$eval_root/logs/formal_${name}_part${slot}.log" 2>&1 &
      pids+=("$!")
    done
  done
  for pid in "${pids[@]}"; do if ! wait "$pid"; then failure=1; fi; done
  [[ "$failure" -eq 0 ]]
done

formal_causal_args=()
for name in "${formal_conditions[@]}"; do
  path="$eval_root/formal/$name"
  mapfile -d '' record_args < <(records_args "$path")
  policy=nav3r_zplusm_mtu3d
  control="${name%_${name##*_}}"
  if [[ "$name" == baseline ]]; then policy=mtu3d_baseline; control=none; fi
  if [[ "$name" == correct_* ]]; then control=none; fi
  "$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
    --selection "$formal_selection" "${record_args[@]}" --indices 0-59 \
    --expected-policy "$policy" --expected-control-mode "$control" \
    --expected-zplusm-rejection-state-policy \
      reset_before_rotation_after_rejection \
    --output "$path/chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${record_args[@]}" --output "$path/video_audit.json"
  formal_causal_args+=(--group "$name=$path")
done
"$python" "$code/scripts/audit_vlnce_v63_causality_and_gate.py" \
  --selection "$formal_selection" --indices 0-59 --role formal \
  --formal-control-seed 42 \
  "${formal_causal_args[@]}" \
  --output "$eval_root/formal/causality_and_gate.json"
"$python" "$code/scripts/analyze_vlnce_multiseed_v30.py" \
  --selection "$formal_selection" --baseline "$eval_root/formal/baseline" \
  --seed "42=$eval_root/formal/correct_42" \
  --seed "123=$eval_root/formal/correct_123" \
  --seed "777=$eval_root/formal/correct_777" --indices 0-59 \
  --bootstrap-samples 100000 \
  --output "$eval_root/formal/formal_three_seed_analysis.json"
touch "$eval_root/formal.pass"
