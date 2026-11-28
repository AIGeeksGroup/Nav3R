#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: $0 SEED FOLD GPU}"
fold="${2:?usage: $0 SEED FOLD GPU}"
gpu="${3:?usage: $0 SEED FOLD GPU}"

case "$seed" in 42|123|777) ;; *) echo "invalid seed" >&2; exit 2;; esac
case "$fold" in 0|1|2|3|4) ;; *) echo "invalid fold" >&2; exit 2;; esac

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V161_CODE:-$root/runtime/staging/v161_online_action_aligned_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
stage2="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
sonata="$runtime/ptv3/checkpoints/sonata.pth"
base="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819"
v132="$base/v132"
v140="$base/v140"
v161="$base/v161"

for file in "$labels" "$stage2" "$sonata"; do test -s "$file"; done
test -s "$code/scripts/train_frozen_mtu3d_objectnav_task_adapter_v119.py"
test -s "$code/scripts/train_ptv3_candidate_token_ranker_v43.py"
test -s "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
mkdir -p "$base"

export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code:$code/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1
export MTU3D_OFFLINE_CHECKPOINT_INIT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ ! -s "$v132/training_report.json" ]]; then
  mkdir -p "$v132"
  "$python" "$code/scripts/train_frozen_mtu3d_objectnav_task_adapter_v119.py" \
    --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
    --stage2-checkpoint "$stage2" --stage2-checkpoint-profile ovon \
    --label "$labels" --output-dir "$v132" --seed "$seed" \
    --steps 6000 --selection-interval 1000 --selection-scene-count 29 \
    --fold-count 5 --fold-index "$fold" --maximum-decisions-per-scene 96 \
    --gradient-accumulation-rows 8 --rank 64 \
    --adapter-variant v132_goal_conditioned \
    --positive-set-objective probability_mass \
    --adapter-lr 1e-3 --gate-lr 2e-3 --raw-aux-weight 0.25 \
    --device cuda:0 >"$v132/run.log" 2>&1
fi

if [[ ! -s "$v140/training_report.json" ]]; then
  mkdir -p "$v140"
  "$python" "$code/scripts/train_ptv3_candidate_token_ranker_v43.py" \
    --project-root "$code" --label "$labels" --output-dir "$v140" \
    --seed "$seed" --selection-scene-count 29 \
    --fold-count 5 --fold-index "$fold" --maximum-decisions-per-scene 96 \
    --steps 24000 --selection-interval 4000 \
    --gradient-accumulation-rows 8 --learning-rate 3e-4 \
    --weight-decay 1e-3 --ranking-margin 0.20 --control-margin 0.10 \
    --ranking-weight 0.5 --control-weight 0.5 \
    --ranker-variant v140_geometric_shell_hierarchical \
    --type-decision-weight 3.0 --within-type-weight 1.0 \
    --type-control-weight 1.0 --multi-positive-hierarchical-v102 \
    --positive-set-objective probability_mass --rank 64 --heads 4 \
    --device cuda:0 >"$v140/run.log" 2>&1
fi

test -s "$v132/best_objectnav_task_adapter.pt"
test -s "$v140/best_point_ranker.pt"
if [[ ! -s "$v161/training_report.json" ]]; then
  mkdir -p "$v161"
  set +e
  "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
    --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
    --stage2-checkpoint "$stage2" --stage2-checkpoint-profile ovon \
    --sonata-checkpoint "$sonata" \
    --point-ranker-checkpoint "$v140/best_point_ranker.pt" \
    --point-ranker-report "$v140/training_report.json" \
    --fusion-mode objectnav_v161 \
    --shared-task-adapter "$v132/best_objectnav_task_adapter.pt" \
    --shared-task-report "$v132/training_report.json" \
    --allow-user-approved-shared-task-ground-shortfall \
    --label "$labels" --output-dir "$v161" --seed "$seed" \
    --steps 3000 --selection-interval 500 --selection-scene-count 29 \
    --fold-count 5 --fold-index "$fold" --maximum-decisions-per-scene 96 \
    --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
    --ranking-weight 0.5 --ranking-margin 0.20 \
    --point-aux-weight 0 --semantic-aux-weight 0 \
    --ground-loss-weight 1 --decision-loss-weight 0 \
    --causal-hard-negative-weight 0.5 --control-abstention-weight 0.1 \
    --harmful-override-weight 1.0 --rescue-weight 1.0 \
    --gate-sparsity-weight 0.01 --decision-wrong-abstention-weight 1.0 \
    --causal-hard-negative-margin 0.05 \
    --checkpoint-selection ground_preservation \
    --multi-positive-ground-loss listwise --raw-gate-warmup-steps 250 \
    --device cuda:0 >"$v161/run.log" 2>&1
  rc=$?
  set -e
  if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi
fi

"$python" - "$base" "$seed" "$fold" <<'PY'
import json
import pathlib
import sys

base = pathlib.Path(sys.argv[1])
payload = {
    "schema": "nav3r-v161-e2e-oof-pipeline-status/v1",
    "seed": int(sys.argv[2]),
    "fold": int(sys.argv[3]),
    "stages": {},
}
for name in ("v132", "v140", "v161"):
    report_path = base / name / "training_report.json"
    report = json.loads(report_path.read_text())
    payload["stages"][name] = {
        "report": str(report_path),
        "status": report.get("status", "complete"),
        "fold_count": (report.get("split_protocol") or {}).get("fold_count"),
        "fold_index": (report.get("split_protocol") or {}).get("fold_index"),
    }
(base / "pipeline_status.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY

printf 'v161 end-to-end OOF pipeline complete: seed=%s fold=%s gpu=%s\n' "$seed" "$fold" "$gpu"
