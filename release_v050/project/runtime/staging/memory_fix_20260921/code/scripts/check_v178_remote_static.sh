#!/usr/bin/env bash
set -euo pipefail
root="${1:?remote workspace root required}"
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
python="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
cd "$stage"
"$python" -m py_compile \
  scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py \
  scripts/aggregate_objectnav_v178_early_quality_three_seed.py \
  scripts/audit_v177_v178_quality_feature_preflight.py \
  scripts/analyze_objectnav_v178_two_scene.py \
  nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py
bash -n scripts/launch_objectnav_v178_early_quality_smoke_h100.sh
bash -n scripts/launch_objectnav_v178_early_quality_three_seed_h100.sh
bash -n scripts/run_objectnav_v26_eval_h100.sh
bash -n scripts/run_objectnav_v178_two_scene_h100.sh
PYTHONPATH="$stage/third_party/MTU3D:$stage" "$python" -m pytest -q \
  nav3r/tests/test_mtu3d_ptv3_early_quality_gate_v178.py \
  nav3r/tests/test_aggregate_objectnav_v178_early_quality_three_seed.py
