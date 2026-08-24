#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
capture="${VLNCE_V30_CAPTURE_ROOT:-$runtime/vlnce/nav3r_v30_20260816/train_capture}"
train_root="${VLNCE_V30_TRAIN_ROOT:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816}"
task_root="${VLNCE_V31_TASK_ROOT:-$runtime/ptv3/vlnce_task_adapter_v31_sg3d_20260816}"
checkpoint="$runtime/mtu3d/checkpoints/stage2-fine-tune-sg3d/pytorch_model.bin"

test -s "$capture/teacher_labels_complete72.jsonl"
test -s "$capture/teacher_merge_report.json"
test -s "$capture/cache_audit.json"
test -s "$capture/zplusm_quality_complete72.json"
test -s "$capture/training_chain_audit.json"
test -s "$capture/wrong_scene_bank_safe.jsonl"
test -s "$capture/wrong_scene_bank_report.json"
test -s "$checkpoint"
mkdir -p "$train_root/logs" "$task_root"

CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$code:$code/third_party/MTU3D" \
HF_HOME="$runtime/physbench_envs/hf_home" \
TORCH_HOME="$runtime/physbench_envs/torch_home" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  "$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python" \
    "$code/scripts/train_frozen_mtu3d_vln_task_adapter_v31.py" \
    --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
    --stage2-checkpoint "$checkpoint" --stage2-checkpoint-profile sg3d \
    --label "$capture/teacher_labels_complete72.jsonl" \
    --output-dir "$task_root" --seed 20260816 --steps 2000 \
    --selection-interval 100 --selection-scene-count 12 \
    --maximum-decisions-per-scene 20 --rank 32 \
    >"$task_root/train.log" 2>&1

task_adapter="$task_root/best_task_adapter.pt"
test -s "$task_adapter"
test -s "$task_root/training_report.json"
"$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python" - \
  "$task_root/training_report.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
if not report["selection"]["gate"]["passed"]:
    raise SystemExit("point-free VLN task adapter failed its held-out train-scene gate")
print("VLN point-free task adapter gate: PASS")
PY

seeds=(42 123 777)
gpus=(3 4 5)
pids=()
for index in 0 1 2; do
  seed="${seeds[$index]}"
  gpu="${gpus[$index]}"
  VLNCE_V30_CAPTURE_ROOT="$capture" \
  VLNCE_V30_TRAIN_ROOT="$train_root" \
  VLNCE_V30_STAGE2_CHECKPOINT="$checkpoint" \
  VLNCE_V30_STAGE2_PROFILE=sg3d \
  VLNCE_V31_TASK_ADAPTER="$task_adapter" \
    bash "$code/scripts/run_train_vlnce_candidate_v30_h100.sh" \
      "$seed" "$gpu" >"$train_root/logs/seed${seed}.log" 2>&1 &
  pids+=("$!")
done

status=0
for index in 0 1 2; do
  if ! wait "${pids[$index]}"; then
    printf 'VLN-CE seed %s training failed\n' "${seeds[$index]}" >&2
    status=1
  fi
done
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi
for seed in "${seeds[@]}"; do
  test -s "$train_root/seed${seed}/best_adapter.pt"
  test -s "$train_root/seed${seed}/training_report.json"
done
printf 'VLN-CE v30 three-seed training: PASS\n'
