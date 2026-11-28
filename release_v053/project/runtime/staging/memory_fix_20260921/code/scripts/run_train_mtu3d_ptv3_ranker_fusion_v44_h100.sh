#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-3}"
fold="${3:-0}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V44_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817}"
ranker_root="${OBJECTNAV_V44_RANKER_ROOT:-$runtime/ptv3/objectnav_v50_candidate_token_ranker_oof5_three_seed_20260817}"
output="${OBJECTNAV_V44_OUTPUT:-$runtime/ptv3/objectnav_v53_mtu3d_ranker_bridge_oof5_three_seed_20260817/seed${seed}/fold${fold}}"
steps="${OBJECTNAV_V44_STEPS:-2000}"
interval="${OBJECTNAV_V44_SELECTION_INTERVAL:-250}"
max_decisions="${OBJECTNAV_V44_MAX_DECISIONS_PER_SCENE:-5}"
fold_count="${OBJECTNAV_V44_FOLD_COUNT:-5}"
selection_scenes="${OBJECTNAV_V44_SELECTION_SCENE_COUNT:-29}"
ranker="$ranker_root/seed${seed}/fold${fold}"

for file in \
  "$capture/teacher_labels_complete600.jsonl" \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json" \
  "$ranker/best_point_ranker.pt" \
  "$ranker/training_report.json"; do
  test -s "$file"
done

"$python" - \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json" \
  "$ranker/training_report.json" <<'PY'
import json, sys
for path in sys.argv[1:-1]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"required v44 input audit failed: {path}")
ranker = json.load(open(sys.argv[-1], encoding="utf-8"))
if not ranker["best_selection"]["strict_information_gate"]["passed"]:
    raise SystemExit("v44 refuses a point ranker that failed its information gate")
PY

mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
exec "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$ranker/best_point_ranker.pt" \
  --point-ranker-report "$ranker/training_report.json" \
  --label "$capture/teacher_labels_complete600.jsonl" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps "$steps" \
  --selection-interval "$interval" \
  --selection-scene-count "$selection_scenes" \
  --fold-count "$fold_count" \
  --fold-index "$fold" \
  --maximum-decisions-per-scene "$max_decisions" \
  --bridge-learning-rate 2e-4 \
  --gate-learning-rate 1e-3 \
  --ranking-weight 0.5 \
  --ranking-margin 0.20 \
  --device cuda:0
