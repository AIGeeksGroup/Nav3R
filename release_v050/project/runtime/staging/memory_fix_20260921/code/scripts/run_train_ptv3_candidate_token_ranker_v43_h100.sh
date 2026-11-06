#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-3}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V43_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816}"
label="$capture/teacher_labels_complete600.jsonl"
output="${OBJECTNAV_V43_RANKER_OUTPUT:-$runtime/ptv3/objectnav_v43_candidate_token_ranker_20260816/seed$seed}"
steps="${OBJECTNAV_V43_RANKER_STEPS:-3000}"
interval="${OBJECTNAV_V43_RANKER_SELECTION_INTERVAL:-250}"
max_decisions="${OBJECTNAV_V43_RANKER_MAX_DECISIONS_PER_SCENE:-50}"
fold_count="${OBJECTNAV_V43_RANKER_FOLD_COUNT:-1}"
fold_index="${OBJECTNAV_V43_RANKER_FOLD_INDEX:-0}"
selection_scene_count="${OBJECTNAV_V43_RANKER_SELECTION_SCENE_COUNT:-29}"
ranker_variant="${OBJECTNAV_V43_RANKER_VARIANT:-v43_flat}"
type_decision_weight="${OBJECTNAV_V43_TYPE_DECISION_WEIGHT:-0.5}"
within_type_weight="${OBJECTNAV_V43_WITHIN_TYPE_WEIGHT:-0.5}"

for file in \
  "$label" \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json"; do
  test -s "$file"
done
"$python" - \
  "$capture/teacher_merge_report.json" \
  "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/wrong_scene_bank_report.json" \
  "$capture/zplusm_quality_complete600.json" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"required v43 audit did not pass: {path}")
PY

mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"
exec "$python" "$code/scripts/train_ptv3_candidate_token_ranker_v43.py" \
  --project-root "$code" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --selection-scene-count "$selection_scene_count" \
  --fold-count "$fold_count" \
  --fold-index "$fold_index" \
  --maximum-decisions-per-scene "$max_decisions" \
  --steps "$steps" \
  --selection-interval "$interval" \
  --learning-rate 3e-4 \
  --ranking-margin 0.20 \
  --control-margin 0.10 \
  --ranking-weight 0.5 \
  --control-weight 0.5 \
  --ranker-variant "$ranker_variant" \
  --type-decision-weight "$type_decision_weight" \
  --within-type-weight "$within_type_weight" \
  --rank 64 --heads 4 --device cuda:0
