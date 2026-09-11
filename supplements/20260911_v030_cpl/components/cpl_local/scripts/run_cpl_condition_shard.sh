#!/usr/bin/env bash
set -euo pipefail

selection="${1:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"
output="${2:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"
condition="${3:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"
worker_gpu="${4:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"
render_gpu="${5:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"
indices="${6:?usage: run_cpl_condition_shard.sh SELECTION OUTPUT CONDITION WORKER_GPU RENDER_GPU INDICES}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
code="$cpl/code"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
mechanism="$runtime/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
wrong_bank="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/wrong_scene_bank_safe.jsonl"

for path in "$selection" "$adapter" "$report" "$task" "$aggregate" "$mechanism"; do
  test -s "$path"
done
test "$worker_gpu" -ge 4 -a "$worker_gpu" -le 7
test "$render_gpu" -ge 4 -a "$render_gpu" -le 7
test "$worker_gpu" -ne "$render_gpu"

policy=nav3r_zplusm_mtu3d
mode=none
active=1
counterfactual=0
bank=""
case "$condition" in
  baseline)
    policy=mtu3d_baseline; mode=none; active=0 ;;
  correct)
    mode=none; counterfactual=1 ;;
  coordinate)
    mode=pre_ptv3_axis_scramble ;;
  raw_rgbd)
    mode=raw_rgbd_ptv3 ;;
  ptv3_zero)
    mode=ptv3_backbone_zero ;;
  semantic_zero)
    mode=semantic_zero ;;
  semantic_shuffle)
    mode=semantic_shuffle ;;
  wrong_scene_1|wrong_scene_2|wrong_scene_3)
    mode="$condition"; bank="$wrong_bank"; test -s "$bank" ;;
  *)
    printf 'unsupported cpl condition: %s\n' "$condition" >&2
    exit 2 ;;
esac

shard_id="${OBJECTNAV_CPL_SHARD_ID:-$(echo "$indices" | tr ',' '_')}"
attempt_tag="${OBJECTNAV_CPL_ATTEMPT_TAG:-attempt1}"
[[ "$shard_id" =~ ^[A-Za-z0-9_.-]+$ ]]
[[ "$attempt_tag" =~ ^[A-Za-z0-9_.-]+$ ]]
target="$output/$condition/worker${worker_gpu}_render${render_gpu}_${shard_id}_${attempt_tag}"
mechanism_arg=""
report_arg=""
aggregate_arg=""
if [[ "$active" == 1 ]]; then
  mechanism_arg="$mechanism"
  report_arg="$report"
  aggregate_arg="$aggregate"
fi

export OBJECTNAV_V26_CODE_ROOT="$code"
# Stream3R is an external read-only runtime dependency and was not vendored
# into the recovered byte-pinned code snapshot.  Leaving this variable unset
# preserves the historical launcher's authoritative $root/code default.
export OBJECTNAV_V26_EVAL_SELECTION="$selection"
export OBJECTNAV_V26_EVAL_SPLIT=val
export OBJECTNAV_V26_EVAL_ROOT="$target"
export OBJECTNAV_V26_POINT_CONTROL="$mode"
export OBJECTNAV_V26_WRONG_SCENE_BANK="$bank"
export OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$counterfactual"
export OBJECTNAV_V26_TASK_ADAPTER="$task"
export OBJECTNAV_V26_ADAPTER_REPORT="$report_arg"
export OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg"
export OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active"
export OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg"
export OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation
export OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="$worker_gpu,$render_gpu"
export OBJECTNAV_V26_HABITAT_GPU_INDEX=1
export NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION="$active"

exec bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
  "$policy" "$adapter" "$worker_gpu" "$indices" rollout
