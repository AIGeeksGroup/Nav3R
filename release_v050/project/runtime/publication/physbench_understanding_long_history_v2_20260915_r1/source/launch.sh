#!/usr/bin/env bash
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
P="$R/publication/physbench_understanding_long_history_v2_20260915_r1"
O="$P/overlay"
tag="${1:?tag}";gpu="${2:?model_gpu}";render="${3:?render_gpu}";indices="${4:?indices}"
export NAV3R_UNDERSTANDING_CONTROLLER="${5:?controller}"
export NAV3R_LONG_HISTORY_RUN_KIND="${6:?smoke or formal}"
[[ "$NAV3R_UNDERSTANDING_CONTROLLER" == baseline || "$NAV3R_UNDERSTANDING_CONTROLLER" == correct ]]
[[ "$tag" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$gpu" == 0 || "$gpu" == 1 ]];[[ "$render" == 0 || "$render" == 1 ]];test "$gpu" -ne "$render"
if [[ "$NAV3R_LONG_HISTORY_RUN_KIND" == smoke ]];then
  [[ "$indices" == 0,1 ]];export OBJECTNAV_V26_MAX_STEPS=64
else
  [[ "$NAV3R_LONG_HISTORY_RUN_KIND" == formal && "$indices" == 0,1,2,3 ]]
  test -e "$P/smoke_audit.json"
  [[ "$(jq -r .passed "$P/smoke_audit.json")" == true ]]
  export OBJECTNAV_V26_MAX_STEPS=500
fi
test ! -e "$P/runs/$tag"
mkdir -p "$P/runs/$tag"
export OBJECTNAV_V26_CODE_ROOT="$R/staging/objectnav_v187_v189_v191_cpl_20260901/code"
export OBJECTNAV_V26_EVAL_SELECTION="$O/selection36.json"
export OBJECTNAV_V26_EVAL_SPLIT=val
export OBJECTNAV_V26_EVAL_ROOT="$P/runs/$tag"
export NAV3R_ACTIVE_SEMANTIC_PROTOCOL=long-history-v2
export OBJECTNAV_V26_TASK_ADAPTER="$R/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
export OBJECTNAV_V26_ADAPTER_REPORT="$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/training_report.json"
export OBJECTNAV_V182_AGGREGATE_REPORT="$R/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
export OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1
export OBJECTNAV_V183_MECHANISM_REPORT="$R/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
export OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=0
export OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation
export OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="$gpu,$render"
export OBJECTNAV_V26_HABITAT_GPU_INDEX=1
export NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION=1
export NAV3R_UNDERSTANDING_OUTPUT="$P/runs/$tag"
export NAV3R_UNDERSTANDING_DEADLINE="${NAV3R_UNDERSTANDING_DEADLINE:?controller must supply safety deadline}"
exec bash "$O/run.sh" nav3r_zplusm_mtu3d "$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt" "$gpu" "$indices" rollout
