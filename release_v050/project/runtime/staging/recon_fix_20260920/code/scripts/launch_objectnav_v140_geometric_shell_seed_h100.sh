#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: $0 SEED GPU}"
gpu="${2:?usage: $0 SEED GPU}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
label="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
audit="$runtime/audits/candidate_control_binding_v128_label600_20260818.json"
v107_report="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed777_20260818/training_report.json"
output="${OBJECTNAV_V140_OUTPUT:-$runtime/ptv3/objectnav_v140_geometric_shell_accum8_seed${seed}_20260818}"
steps="${OBJECTNAV_V140_STEPS:-24000}"
selection_interval="${OBJECTNAV_V140_SELECTION_INTERVAL:-4000}"
maximum_decisions_per_scene="${OBJECTNAV_V140_MAXIMUM_DECISIONS_PER_SCENE:-96}"
gradient_accumulation_rows="${OBJECTNAV_V140_GRADIENT_ACCUMULATION_ROWS:-8}"

if (( steps < 1 || selection_interval < 1 || maximum_decisions_per_scene < 1 || gradient_accumulation_rows < 1 )); then
  echo "v140 runtime sizes must be positive" >&2
  exit 2
fi

for file in "$label" "$audit" "$v107_report"; do test -s "$file"; done
"$python" - "$label" "$audit" "$v107_report" <<'PY'
import hashlib
import json
import pathlib
import sys

label, audit_path, source_path = map(pathlib.Path, sys.argv[1:])
audit = json.loads(audit_path.read_text())
source = json.loads(source_path.read_text())
digest = hashlib.sha256(label.read_bytes()).hexdigest()
if audit.get("status") != "pass" or audit.get("gates", {}).get("passed") is not True:
    raise SystemExit("v140 requires a passing exact-label coordinate-control audit")
if audit.get("labels_sha256") != digest:
    raise SystemExit("v140 control audit/teacher label identity drifted")
rates = audit.get("rates", {})
if rates.get("coordinate_changed_evidence_candidate_fraction", 0) < 0.95:
    raise SystemExit("v140 requires coordinate changes on >=95% evidence candidates")
if rates.get("shell_changed_evidence_candidate_fraction", 0) < 0.50:
    raise SystemExit("v140 requires shell changes on >=50% evidence candidates")
if source.get("ranker_variant") != "v107_max_type_hierarchical":
    raise SystemExit("v140 fallback source is not v107")
if source.get("formal_hm3d_validation_touched") is not False:
    raise SystemExit("v140 fallback source touched formal HM3D validation")
conditions = source.get("best_selection", {}).get("conditions", {})
correct = float(conditions["correct"]["top1_accuracy"])
coordinate = float(conditions["coordinate_shuffle"]["top1_accuracy"])
semantic = float(conditions["semantic_shuffle"]["top1_accuracy"])
zero = float(conditions["ptv3_backbone_zero"]["top1_accuracy"])
if not (correct - coordinate < 0.01):
    raise SystemExit("v140 fallback was not triggered by v107 coordinate insensitivity")
if not (correct - semantic >= 0.01 and correct - zero >= 0.03):
    raise SystemExit("v140 fallback source lacks semantic/PTv3 information")
PY

mkdir -p "$output"
export PYTHONPATH="$code"
export CUDA_VISIBLE_DEVICES="$gpu"
"$python" "$code/scripts/train_ptv3_candidate_token_ranker_v43.py" \
  --project-root "$code" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --selection-scene-count 29 \
  --fold-count 1 \
  --fold-index 0 \
  --maximum-decisions-per-scene "$maximum_decisions_per_scene" \
  --steps "$steps" \
  --selection-interval "$selection_interval" \
  --gradient-accumulation-rows "$gradient_accumulation_rows" \
  --learning-rate 3e-4 \
  --weight-decay 1e-3 \
  --ranking-margin 0.20 \
  --control-margin 0.10 \
  --ranking-weight 0.5 \
  --control-weight 0.5 \
  --ranker-variant v140_geometric_shell_hierarchical \
  --type-decision-weight 3.0 \
  --within-type-weight 1.0 \
  --type-control-weight 1.0 \
  --multi-positive-hierarchical-v102 \
  --positive-set-objective probability_mass \
  --rank 64 \
  --heads 4 \
  --device cuda:0
