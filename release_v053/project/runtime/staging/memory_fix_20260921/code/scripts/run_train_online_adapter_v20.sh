#!/usr/bin/env bash
set -euo pipefail

SEED="${1:?usage: run_train_online_adapter_v20.sh SEED GPU [STEPS]}"
GPU="${2:?missing GPU}"
STEPS="${3:-600}"
case "$SEED" in 42|123|777) ;; *) printf 'invalid seed\n' >&2; exit 2 ;; esac

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/code"
RUNTIME="$ROOT/runtime"
COLLECT="${OBJECTNAV_TRAIN_EXP_ROOT:-$RUNTIME/objectnav_hm3d_v2/online_training_v20_20260815}"
OUTPUT="${ONLINE_ADAPTER_OUTPUT:-$RUNTIME/ptv3/online_point_memory_v22_multineg/seed${SEED}}"
PYTHON="$RUNTIME/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
INIT="${ONLINE_INIT_ADAPTER:-}"

LABEL_ARGS=()
while IFS= read -r -d '' label; do
  LABEL_ARGS+=(--label "$label")
done < <(find "$COLLECT" -name teacher_labels.jsonl -type f -print0 | sort -z)
if [[ "${#LABEL_ARGS[@]}" -eq 0 ]]; then
  printf 'no teacher label files under %s\n' "$COLLECT" >&2
  exit 3
fi
INIT_ARGS=()
if [[ -n "$INIT" ]]; then
  test -s "$INIT"
  INIT_ARGS+=(--init-adapter "$INIT")
fi
mkdir -p "$OUTPUT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE:$RUNTIME/ptv3/sonata"
export HF_HOME="$RUNTIME/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$RUNTIME/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec "$PYTHON" "$CODE/scripts/train_online_ptv3_mtu3d_v20.py" \
  --project-root "$CODE" \
  --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage2-checkpoint "$RUNTIME/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$RUNTIME/ptv3/checkpoints/sonata.pth" \
  --sonata-source "$RUNTIME/ptv3/sonata" \
  "${LABEL_ARGS[@]}" \
  --output-dir "$OUTPUT" \
  "${INIT_ARGS[@]}" \
  --seed "$SEED" --steps "$STEPS" \
  --selection-interval 50 --selection-scene-count 2 \
  --point-token-count 512 \
  --adapter-lr 1e-4 --gate-lr 5e-4 \
  --causal-margin 0.05 \
  --baseline-ranking-weight 0.5 \
  --wrong-cache-ranking-weight 0.5 \
  --shuffled-position-ranking-weight 0.5 \
  --wrong-negative-count 3 \
  --control-distillation-weight 0.25
