#!/usr/bin/env bash
set -euo pipefail

policy="${1:?usage: run_objectnav_v26_eval_h100.sh POLICY ADAPTER GPU INDICES SHARD}"
adapter="${2:?usage: run_objectnav_v26_eval_h100.sh POLICY ADAPTER GPU INDICES SHARD}"
gpu="${3:?usage: run_objectnav_v26_eval_h100.sh POLICY ADAPTER GPU INDICES SHARD}"
indices="${4:?usage: run_objectnav_v26_eval_h100.sh POLICY ADAPTER GPU INDICES SHARD}"
shard="${5:?usage: run_objectnav_v26_eval_h100.sh POLICY ADAPTER GPU INDICES SHARD}"

if [[ "$policy" != "mtu3d_baseline" && "$policy" != "nav3r_zplusm_mtu3d" ]]; then
  printf 'invalid policy: %s\n' "$policy" >&2
  exit 2
fi

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V26_CODE_ROOT:-$root/code}"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
zplusm_source="${OBJECTNAV_V26_ZPLUSM_SOURCE:-$root/code}"
selection="${OBJECTNAV_V26_EVAL_SELECTION:-$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json}"
split="${OBJECTNAV_V26_EVAL_SPLIT:-val}"
exp="${OBJECTNAV_V26_EVAL_ROOT:-$runtime/objectnav_hm3d_v2/formal_candidate_local_v30_all386_20260816}"
out="$exp/$shard"
control="${OBJECTNAV_V26_POINT_CONTROL:-none}"
wrong_scene_bank="${OBJECTNAV_V26_WRONG_SCENE_BANK:-}"
task_adapter="${OBJECTNAV_V26_TASK_ADAPTER:-}"
adapter_report="${OBJECTNAV_V26_ADAPTER_REPORT:-}"
v170_fast_aggregate_report="${OBJECTNAV_V170_FAST_AGGREGATE_REPORT:-}"
v171_fast_aggregate_report="${OBJECTNAV_V171_FAST_AGGREGATE_REPORT:-}"
v172_aggregate_report="${OBJECTNAV_V172_AGGREGATE_REPORT:-}"
v178_aggregate_report="${OBJECTNAV_V178_AGGREGATE_REPORT:-}"
v182_aggregate_report="${OBJECTNAV_V182_AGGREGATE_REPORT:-}"
v183_active_class_safe="${OBJECTNAV_V183_ACTIVE_CLASS_SAFE:-0}"
v183_mechanism_report="${OBJECTNAV_V183_MECHANISM_REPORT:-}"
v182b_bare_adapter="${OBJECTNAV_V182B_BARE_ADAPTER:-0}"
v182b_pipeline_smoke_only="${OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY:-0}"
v182b_exploratory="${OBJECTNAV_V182B_EXPLORATORY:-0}"
v175_bounded_source_pilot="${OBJECTNAV_V175_BOUNDED_SOURCE_PILOT:-0}"
shared_counterfactual_audit="${OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152:-0}"
v166_exploratory="${OBJECTNAV_V166_EXPLORATORY_OOF:-0}"
max_steps="${OBJECTNAV_V26_MAX_STEPS:-500}"
chain_smoke="${OBJECTNAV_V26_CHAIN_SMOKE:-0}"
zplusm_update_schedule="${OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE:-every_observation}"
task_adapter_args=()
adapter_report_args=()
v170_fast_aggregate_args=()
v171_fast_aggregate_args=()
v172_aggregate_args=()
v178_aggregate_args=()
v182_aggregate_args=()
v183_active_class_safe_args=()
v182b_bare_adapter_args=()
v182b_pipeline_smoke_only_args=()
v182b_exploratory_args=()
v175_bounded_source_pilot_args=()
wrong_scene_args=()
shared_counterfactual_args=()
v166_exploratory_args=()
chain_smoke_args=()
if [[ "$control" == wrong_scene_* ]]; then
  test -s "$wrong_scene_bank"
  wrong_scene_args=(--wrong-scene-bank "$wrong_scene_bank")
elif [[ -n "$wrong_scene_bank" ]]; then
  printf 'OBJECTNAV_V26_WRONG_SCENE_BANK is valid only for wrong_scene controls\n' >&2
  exit 2
fi

test -s "$selection"
test -s "$adapter"
if [[ -n "$task_adapter" ]]; then
  test -s "$task_adapter"
  task_adapter_args=(--task-adapter "$task_adapter")
fi
if [[ -n "$adapter_report" ]]; then
  test -s "$adapter_report"
  adapter_report_args=(--adapter-report "$adapter_report")
fi
if [[ -n "$v170_fast_aggregate_report" ]]; then
  test -s "$v170_fast_aggregate_report"
  v170_fast_aggregate_args=(
    --v170-fast-aggregate-report "$v170_fast_aggregate_report"
  )
fi
if [[ -n "$v171_fast_aggregate_report" ]]; then
  test -s "$v171_fast_aggregate_report"
  v171_fast_aggregate_args=(
    --v171-fast-aggregate-report "$v171_fast_aggregate_report"
  )
fi
if [[ -n "$v172_aggregate_report" ]]; then
  test -s "$v172_aggregate_report"
  v172_aggregate_args=(--v172-aggregate-report "$v172_aggregate_report")
fi
if [[ -n "$v178_aggregate_report" ]]; then
  test -s "$v178_aggregate_report"
  v178_aggregate_args=(--v178-aggregate-report "$v178_aggregate_report")
fi
if [[ -n "$v182_aggregate_report" ]]; then
  test -s "$v182_aggregate_report"
  v182_aggregate_args=(--v182-aggregate-report "$v182_aggregate_report")
fi
if [[ "$v183_active_class_safe" == "1" ]]; then
  if [[ "$policy" != "nav3r_zplusm_mtu3d" ]]; then
    printf 'v183 active-class safety requires the Nav3R point policy\n' >&2
    exit 2
  fi
  test -s "$v182_aggregate_report"
  test -s "$v183_mechanism_report"
  v183_active_class_safe_args=(
    --enable-v183-active-class-safe
    --v183-mechanism-report "$v183_mechanism_report"
  )
elif [[ "$v183_active_class_safe" != "0" || -n "$v183_mechanism_report" ]]; then
  printf 'OBJECTNAV_V183_ACTIVE_CLASS_SAFE must be 1 when a v183 report is supplied\n' >&2
  exit 2
fi
if [[ "$v182b_bare_adapter" == "1" ]]; then
  if [[ "$policy" != "nav3r_zplusm_mtu3d" || -n "$task_adapter" ]]; then
    printf 'OBJECTNAV_V182B_BARE_ADAPTER requires the Nav3R point policy and no task adapter\n' >&2
    exit 2
  fi
  test -s "$adapter_report"
  test -s "$v182_aggregate_report"
  v182b_bare_adapter_args=(--allow-v182b-bare-adapter)
elif [[ "$v182b_bare_adapter" != "0" ]]; then
  printf 'OBJECTNAV_V182B_BARE_ADAPTER must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$v175_bounded_source_pilot" == "1" ]]; then
  if [[ "$policy" != "nav3r_zplusm_mtu3d" || "$split" != "val" || "$control" != "none" || "$max_steps" != "500" ]]; then
    printf 'v175 bounded-source pilot requires Nav3R, val, correct cloud, and 500 steps\n' >&2
    exit 2
  fi
  if [[ -n "$v172_aggregate_report" ]]; then
    printf 'v175 bounded-source pilot forbids a v172 aggregate\n' >&2
    exit 2
  fi
  v175_bounded_source_pilot_args=(--allow-v175-bounded-source-pilot)
elif [[ "$v175_bounded_source_pilot" != "0" ]]; then
  printf 'OBJECTNAV_V175_BOUNDED_SOURCE_PILOT must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$shared_counterfactual_audit" == "1" ]]; then
  if [[ "$policy" != "nav3r_zplusm_mtu3d" || "$control" != "none" ]]; then
    printf 'v152 shared counterfactual audit requires the unmodified Nav3R arm\n' >&2
    exit 2
  fi
  shared_counterfactual_args=(--shared-counterfactual-audit-v152)
elif [[ "$shared_counterfactual_audit" != "0" ]]; then
  printf 'OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152 must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$v166_exploratory" == "1" ]]; then
  if [[ "$policy" != "nav3r_zplusm_mtu3d" || "$split" != "train" ]]; then
    printf 'v166 exploratory OOF requires Nav3R policy on split=train\n' >&2
    exit 2
  fi
  v166_exploratory_args=(--allow-v166-exploratory-oof)
elif [[ "$v166_exploratory" != "0" ]]; then
  printf 'OBJECTNAV_V166_EXPLORATORY_OOF must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$chain_smoke" == "1" ]]; then
  if [[ "$split" != "train" || "$max_steps" != "20" || "$indices" == *,* ]]; then
    printf 'OBJECTNAV_V26_CHAIN_SMOKE requires split=train, max_steps=20, one index\n' >&2
    exit 2
  fi
  chain_smoke_args=(--allow-objectnav-chain-smoke)
elif [[ "$chain_smoke" != "0" ]]; then
  printf 'OBJECTNAV_V26_CHAIN_SMOKE must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$v182b_pipeline_smoke_only" == "1" ]]; then
  if [[ "$v182b_bare_adapter" != "1" || "$chain_smoke" != "1" ]]; then
    printf 'OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY requires OBJECTNAV_V182B_BARE_ADAPTER=1 and OBJECTNAV_V26_CHAIN_SMOKE=1\n' >&2
    exit 2
  fi
  v182b_pipeline_smoke_only_args=(--v182b-pipeline-smoke-only)
elif [[ "$v182b_pipeline_smoke_only" != "0" ]]; then
  printf 'OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$v182b_exploratory" == "1" ]]; then
  if [[ "$v182b_bare_adapter" != "1" ]]; then
    printf 'OBJECTNAV_V182B_EXPLORATORY requires OBJECTNAV_V182B_BARE_ADAPTER=1\n' >&2
    exit 2
  fi
  printf 'NOT_CONFIRMATORY: OBJECTNAV_V182B_EXPLORATORY=1 admits exploratory best-seed provenance; records are labelled exploratory_best_seed=true\n' >&2
  v182b_exploratory_args=(--allow-v182b-exploratory-provenance)
elif [[ "$v182b_exploratory" != "0" ]]; then
  printf 'OBJECTNAV_V182B_EXPLORATORY must be 0 or 1\n' >&2
  exit 2
fi
if [[ "$split" != "train" && "$split" != "val" ]]; then
  printf 'OBJECTNAV_V26_EVAL_SPLIT must be train or val\n' >&2
  exit 2
fi
if [[ "$zplusm_update_schedule" != "every_observation" && "$zplusm_update_schedule" != "defer_until_translation" && "$zplusm_update_schedule" != "defer_commit_until_translation" ]]; then
  printf 'OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE must be every_observation, defer_until_translation, or defer_commit_until_translation\n' >&2
  exit 2
fi
if [[ -n "${OBJECTNAV_V26_SCENE_ROOT:-}" ]]; then
  scene_root="$OBJECTNAV_V26_SCENE_ROOT"
elif [[ "$split" == "train" ]]; then
  scene_root="$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
else
  scene_root="$runtime/habitat/data/scene_datasets/hm3d"
fi
if [[ ! -d "$scene_root" ]]; then
  printf 'ObjectNav scene root does not exist: %s\n' "$scene_root" >&2
  exit 2
fi
if [[ ! -d "$zplusm_source/stream3r/models" ]]; then
  printf 'ZPlusM/Stream3R source root is invalid: %s\n' "$zplusm_source" >&2
  exit 2
fi
if ! [[ "$max_steps" =~ ^[1-9][0-9]*$ ]]; then
  printf 'OBJECTNAV_V26_MAX_STEPS must be a positive integer\n' >&2
  exit 2
fi
selection_episode_count="$(jq -er '.episodes | length' "$selection")"
if [[ "$selection_episode_count" -lt 1 ]]; then
  printf 'selection contains no episodes: %s\n' "$selection" >&2
  exit 2
fi
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="${OBJECTNAV_V26_CUDA_VISIBLE_DEVICES:-$gpu}"
habitat_gpu_index="${OBJECTNAV_V26_HABITAT_GPU_INDEX:-0}"
export PYTHONPATH="$code:$zplusm_source"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="$runtime/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \
  --root "$code" \
  --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
  --scene-root "$scene_root" \
  --split "$split" --selection "$selection" \
  --episode-count "$selection_episode_count" \
  --maximum-episodes-per-scene 100 --selection-seed 20260821 \
  --selection-candidates-per-category 0 \
  --gpu-index "$habitat_gpu_index" --maximum-navmesh-snap-m inf \
  --maximum-navmesh-horizontal-snap-m 0.0001 \
  --navmesh-alignment-audit-m 0.0001 \
  --maximum-initial-scan-displacement-m 0.0001 \
  --output-root "$out" --policy "$policy" --indices "$indices" \
  --candidate-local-control-mode "$control" \
  "${shared_counterfactual_args[@]}" \
  "${v166_exploratory_args[@]}" \
  "${chain_smoke_args[@]}" \
  "${v175_bounded_source_pilot_args[@]}" \
  "${wrong_scene_args[@]}" \
  --sensor-width 360 --sensor-height 640 --hfov-deg 42 \
  --max-steps "$max_steps" \
  --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
  --zplusm-reconstruction-window 2 \
  --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --zplusm-navigation-update-schedule "$zplusm_update_schedule" \
  --decision-interval 0 --observation-window 8 \
  --success-distance 0.10 --move-forward-step 0.25 \
  --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 30 --turn-threshold-deg 16 \
  --video-fps 6 \
  --mtu3d-python "$worker" \
  --worker-script "$code/scripts/mtu3d_objectnav_worker.py" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --adapter "$adapter" \
  "${adapter_report_args[@]}" \
  "${v170_fast_aggregate_args[@]}" \
  "${v171_fast_aggregate_args[@]}" \
  "${v172_aggregate_args[@]}" \
  "${v178_aggregate_args[@]}" \
  "${v182_aggregate_args[@]}" \
  "${v183_active_class_safe_args[@]}" \
  "${v182b_bare_adapter_args[@]}" \
  "${v182b_pipeline_smoke_only_args[@]}" \
  "${v182b_exploratory_args[@]}" \
  "${task_adapter_args[@]}" \
  --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$runtime/ptv3/sonata" \
  --fastsam-source-parent "$code/third_party" \
  --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"
