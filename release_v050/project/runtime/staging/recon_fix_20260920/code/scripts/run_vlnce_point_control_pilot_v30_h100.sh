#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
exp="$runtime/vlnce/nav3r_v30_20260816"
selection="$exp/val_unseen_selection60.json"
bank="$exp/train_capture/wrong_scene_bank_safe.jsonl"
train_root="${VLNCE_V30_TRAIN_ROOT:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816}"
pilot="$exp/pilot_strict"
controls="$exp/pilot_point_controls"
indices="${VLNCE_V30_CONTROL_INDICES:-0,1}"
modes=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)
seeds=(42 123 777)
gpus=(3 4 5 6 7)

test -s "$selection"
test -s "$bank"
test -s "$pilot/three_seed_pilot_analysis.json"
mkdir -p "$controls/logs"

run_one() {
  local mode="$1"
  local seed="$2"
  local gpu="$3"
  local adapter="$train_root/seed${seed}/best_adapter.pt"
  local shard="control_${mode}_seed${seed}"
  local wrong_bank=""
  test -s "$adapter"
  if [[ "$mode" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  VLNCE_EXP_ROOT="$exp" VLNCE_SPLIT=val_unseen VLNCE_ADAPTER="$adapter" \
  VLNCE_POINT_CONTROL="$mode" VLNCE_WRONG_SCENE_BANK="$wrong_bank" \
    bash "$code/scripts/run_vlnce_mtu3d_ab_h100.sh" \
      run nav3r_zplusm_mtu3d "$gpu" "$indices" "$shard"
}

jobs=()
for mode in "${modes[@]}"; do
  for seed in "${seeds[@]}"; do jobs+=("$mode:$seed"); done
done
for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=()
  names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    item="${jobs[$((offset+slot))]}"
    mode="${item%%:*}"
    seed="${item##*:}"
    run_one "$mode" "$seed" "${gpus[$slot]}" \
      >"$controls/logs/${mode}_seed${seed}.log" 2>&1 &
    pids+=("$!")
    names+=("${mode}_seed${seed}")
  done
  failed=0
  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
      printf 'VLN-CE control pilot failed: %s\n' "${names[$index]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

analysis_args=()
for seed in "${seeds[@]}"; do
  correct="$exp/val_unseen_nav3r_zplusm_mtu3d_shardpilot_seed${seed}"
  analysis_args+=(--correct "$seed=$correct")
  for mode in "${modes[@]}"; do
    directory="$exp/val_unseen_nav3r_zplusm_mtu3d_shardcontrol_${mode}_seed${seed}"
    records=("$directory"/records_*.jsonl)
    if [[ ${#records[@]} -ne 1 || ! -s "${records[0]}" ]]; then
      printf 'VLN-CE control record missing or ambiguous: %s seed %s\n' "$mode" "$seed" >&2
      exit 2
    fi
    "$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
      --selection "$selection" --record "${records[0]}" --indices "$indices" \
      --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$mode" \
      --output "$controls/${mode}_seed${seed}_chain_audit.json"
    "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${records[0]}" \
      --output "$controls/${mode}_seed${seed}_video_audit.json"
    analysis_args+=(--control "$mode:$seed=$directory")
  done
done

"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task vlnce --selection "$selection" "${analysis_args[@]}" \
  --indices "$indices" --bootstrap-samples 10000 \
  --output "$controls/three_seed_point_control_pilot_analysis.json"
printf 'VLN-CE v30 three-seed online point-control pilot: PASS\n'
