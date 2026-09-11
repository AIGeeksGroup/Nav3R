#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${RUNTIME_ROOT:-$PROJECT_ROOT/runtime/ptv3}"
PYTHON="${PYTHON:-$RUNTIME_ROOT/conda_env/bin/python}"
STATUS_DIR="$RUNTIME_ROOT/status"
LOG_DIR="$RUNTIME_ROOT/logs"
SMOKE_RESULT="$RUNTIME_ROOT/real_ovon_adapter_smoke_deterministic_v3_cached/result.json"
OUTPUT_DIR="$RUNTIME_ROOT/real_ovon_adapter_seed42_cached_20260804"
LOG_FILE="$LOG_DIR/real_ovon_adapter_seed42_cached_20260804.log"
LOCK_DIR="$STATUS_DIR/real_ovon_formal_guard.lock"

mkdir -p "$STATUS_DIR" "$LOG_DIR"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "formal_guard_already_running"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
echo "$$" > "$STATUS_DIR/real_ovon_formal_guard.pid"

# Wait for the deterministic smoke result, but fail promptly if its guard died.
for _ in $(seq 1 360); do
  if [[ -f "$SMOKE_RESULT" ]]; then
    break
  fi
  smoke_pid="$(cat "$STATUS_DIR/real_ovon_smoke_guard.pid" 2>/dev/null || true)"
  if [[ -n "$smoke_pid" ]] && ! kill -0 "$smoke_pid" 2>/dev/null; then
    echo "smoke_guard_stopped_without_result"
    exit 3
  fi
  sleep 60
done
[[ -f "$SMOKE_RESULT" ]] || { echo "smoke_result_timeout"; exit 4; }

"$PYTHON" - "$SMOKE_RESULT" <<'PY'
import json, sys
result = json.load(open(sys.argv[1], encoding="utf-8"))
assert result["status"] == "passed"
assert not result["frozen_gradient_seen"]
assert result["navigation_parameters_bitwise_unchanged"]
assert result["sonata_backbone_parameters_bitwise_unchanged"]
assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
print("deterministic_smoke_verified")
PY

if [[ -f "$OUTPUT_DIR/result.json" ]]; then
  echo "formal_result_already_present"
  exit 0
fi
if [[ -d "$OUTPUT_DIR" ]] && find "$OUTPUT_DIR" -mindepth 1 -print -quit | grep -q .; then
  echo "formal_output_directory_nonempty_refusing_to_overwrite"
  exit 5
fi

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "$processes" && "$memory" -lt 1536 && "$utilization" -lt 5 ]]
}

for _ in $(seq 1 360); do
  if gpu_idle_once; then
    sleep 8
    if gpu_idle_once; then
      cd "$PROJECT_ROOT"
      export PATH="$RUNTIME_ROOT/conda_env/bin:$PATH"
      export LD_LIBRARY_PATH="$RUNTIME_ROOT/conda_env/lib:${LD_LIBRARY_PATH:-}"
      export HF_HOME="$RUNTIME_ROOT/hf_home"
      export TORCH_HOME="$RUNTIME_ROOT/torch_home"
      export CUBLAS_WORKSPACE_CONFIG=:4096:8
      "$PYTHON" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
        --steps 40 \
        --eval-every 10 \
        --train-decisions-per-scene 8 \
        --validation-decisions 16 \
        --seed 42 \
        --output-dir "$OUTPUT_DIR" >"$LOG_FILE" 2>&1
      echo "formal_training_complete"
      exit 0
    fi
  fi
  sleep 60
done

echo "gpu_not_idle_before_formal_timeout"
exit 6
