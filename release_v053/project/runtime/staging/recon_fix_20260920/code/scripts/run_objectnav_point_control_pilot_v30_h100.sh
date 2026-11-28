#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v30_mtu3d_official120_20260816"
bank="$capture/wrong_scene_bank_safe.jsonl"
train_root="${OBJECTNAV_V30_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v31_mtu3d_official_20260816}"
pilot="${OBJECTNAV_V30_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/pilot_candidate_local_v31_strict_20260816}"
controls="$pilot/online_point_controls"
indices="${OBJECTNAV_V30_CONTROL_INDICES:-0,1}"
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
  local shard="${mode}_seed${seed}"
  local wrong_bank=""
  test -s "$adapter"
  if [[ "$mode" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  OBJECTNAV_V26_EVAL_ROOT="$controls" \
  OBJECTNAV_V26_POINT_CONTROL="$mode" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$wrong_bank" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" "$indices" "$shard"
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
      printf 'control pilot failed: %s\n' "${names[$index]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

analysis_args=()
for seed in "${seeds[@]}"; do
  analysis_args+=(--correct "$seed=$pilot/candidate_seed${seed}")
  for mode in "${modes[@]}"; do
    directory="$controls/${mode}_seed${seed}"
    records=("$directory"/records_*.jsonl)
    if [[ ${#records[@]} -ne 1 || ! -s "${records[0]}" ]]; then
      printf 'control record missing or ambiguous: %s seed %s\n' "$mode" "$seed" >&2
      exit 2
    fi
    require_zplusm=(--require-zplusm)
    if [[ "$mode" == raw_rgbd_ptv3 ]]; then require_zplusm=(); fi
    "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
      --selection "$selection" --record "${records[0]}" --indices "$indices" \
      --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$mode" \
      "${require_zplusm[@]}" \
      --output "$controls/${mode}_seed${seed}_chain_audit.json"
    "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${records[0]}" \
      --output "$controls/${mode}_seed${seed}_video_audit.json"
    analysis_args+=(--control "$mode:$seed=$directory")
  done
done

"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" "${analysis_args[@]}" \
  --indices "$indices" --bootstrap-samples 10000 \
  --output "$controls/three_seed_point_control_pilot_analysis.json"
printf 'ObjectNav v31 three-seed online point-control pilot: PASS\n'
