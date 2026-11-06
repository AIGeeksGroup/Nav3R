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
code="$root/code"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
selection="${OBJECTNAV_V26_EVAL_SELECTION:-$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json}"
exp="${OBJECTNAV_V26_EVAL_ROOT:-$runtime/objectnav_hm3d_v2/formal_candidate_local_v30_all386_20260816}"
out="$exp/$shard"
control="${OBJECTNAV_V26_POINT_CONTROL:-none}"
wrong_scene_bank="${OBJECTNAV_V26_WRONG_SCENE_BANK:-}"
task_adapter="${OBJECTNAV_V26_TASK_ADAPTER:-}"
adapter_report="${OBJECTNAV_V26_ADAPTER_REPORT:-}"
shared_counterfactual_audit="${OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152:-0}"
task_adapter_args=()
adapter_report_args=()
wrong_scene_args=()
shared_counterfactual_args=()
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
selection_episode_count="$(jq -er '.episodes | length' "$selection")"
if [[ "$selection_episode_count" -lt 1 ]]; then
  printf 'selection contains no episodes: %s\n' "$selection" >&2
  exit 2
fi
mkdir -p "$out"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"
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
  --scene-root "$runtime/habitat/data/scene_datasets/hm3d" \
  --split val --selection "$selection" \
  --episode-count "$selection_episode_count" \
  --maximum-episodes-per-scene 100 --selection-seed 20260821 \
  --selection-candidates-per-category 0 \
  --gpu-index 0 --maximum-navmesh-snap-m inf \
  --maximum-navmesh-horizontal-snap-m 0.0001 \
  --navmesh-alignment-audit-m 0.0001 \
  --maximum-initial-scan-displacement-m 0.0001 \
  --output-root "$out" --policy "$policy" --indices "$indices" \
  --candidate-local-control-mode "$control" \
  "${shared_counterfactual_args[@]}" \
  "${wrong_scene_args[@]}" \
  --sensor-width 360 --sensor-height 640 --hfov-deg 42 \
  --max-steps 500 \
  --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
  --zplusm-reconstruction-window 2 \
  --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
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
  "${task_adapter_args[@]}" \
  --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$runtime/ptv3/sonata" \
  --fastsam-source-parent "$code/third_party" \
  --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"
