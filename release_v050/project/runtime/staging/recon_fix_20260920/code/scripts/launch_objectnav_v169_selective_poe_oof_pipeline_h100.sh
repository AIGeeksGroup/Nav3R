#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: $0 SEED FOLD GPU}"
fold="${2:?usage: $0 SEED FOLD GPU}"
gpu="${3:?usage: $0 SEED FOLD GPU}"
case "$seed" in 42|123|777) ;; *) echo "invalid seed" >&2; exit 2;; esac
case "$fold" in 0|1|2|3|4) ;; *) echo "invalid fold" >&2; exit 2;; esac
case "$gpu" in 4|5|6|7) ;; *) echo "v169 uses GPU4-7 only" >&2; exit 2;; esac

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V169_CODE:-$root/runtime/staging/v169_selective_poe_20260820}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
source="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819"
output="${OBJECTNAV_V169_OUTPUT:-$runtime/ptv3/objectnav_v169_selective_poe_e2e_oof_seed${seed}_fold${fold}_20260820}"

for file in \
  "$labels" \
  "$source/v132/best_objectnav_task_adapter.pt" \
  "$source/v132/training_report.json" \
  "$source/v140/best_point_ranker.pt" \
  "$source/v140/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$code/nav3r/integration/mtu3d_ptv3_selective_poe_v169.py"; do
  test -s "$file"
done
if [[ -s "$output/training_report.json" ]]; then
  echo "v169 output already complete: $output"
  exit 0
fi
mkdir -p "$output"

export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code:$code/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1
export MTU3D_OFFLINE_CHECKPOINT_INIT=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4

set +e
"$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$source/v140/best_point_ranker.pt" \
  --point-ranker-report "$source/v140/training_report.json" \
  --fusion-mode objectnav_v169 \
  --shared-task-adapter "$source/v132/best_objectnav_task_adapter.pt" \
  --shared-task-report "$source/v132/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$labels" --output-dir "$output" --seed "$seed" \
  --steps 6000 --selection-interval 500 --selection-scene-count 29 \
  --fold-count 5 --fold-index "$fold" --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
  --ranking-weight 0.25 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --causal-hard-negative-weight 0.5 --control-abstention-weight 0.1 \
  --harmful-override-weight 1.0 --rescue-weight 1.0 \
  --gate-sparsity-weight 0.01 --decision-wrong-abstention-weight 1.0 \
  --expert-loss-weight 1.0 --advantage-gate-weight 1.0 \
  --causal-hard-negative-margin 0.05 \
  --checkpoint-selection ground_preservation \
  --multi-positive-ground-loss listwise --raw-gate-warmup-steps 0 \
  --device cuda:0 >"$output/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi
test -s "$output/training_report.json"

"$python" - "$output" "$seed" "$fold" <<'PY'
import json
import pathlib
import sys

output = pathlib.Path(sys.argv[1])
report = json.loads((output / "training_report.json").read_text())
payload = {
    "schema": "nav3r-v169-selective-poe-oof-pipeline-status/v1",
    "seed": int(sys.argv[2]),
    "fold": int(sys.argv[3]),
    "status": report.get("status"),
    "best_step": report.get("best_step"),
    "report": str(output / "training_report.json"),
    "records": str(output / "final_causal_records.jsonl"),
    "dynamic_audit_passed": (
        report.get("v169_dynamic_selective_audit") or {}
    ).get("passed"),
}
(output / "pipeline_status.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY

printf 'v169 selective PoE OOF complete: seed=%s fold=%s gpu=%s\n' "$seed" "$fold" "$gpu"
