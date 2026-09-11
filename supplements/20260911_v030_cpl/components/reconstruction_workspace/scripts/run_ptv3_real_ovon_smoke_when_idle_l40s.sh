#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${RUNTIME_ROOT:-$PROJECT_ROOT/runtime/ptv3}"
PYTHON="${PYTHON:-$RUNTIME_ROOT/conda_env/bin/python}"
LOG_DIR="$RUNTIME_ROOT/logs"
STATUS_DIR="$RUNTIME_ROOT/status"
LOCK_DIR="$STATUS_DIR/real_ovon_smoke_guard.lock"
OUTPUT_DIR="$RUNTIME_ROOT/real_ovon_adapter_smoke_deterministic_v3_cached"
LOG_FILE="$LOG_DIR/real_ovon_adapter_smoke_deterministic_v3_cached.log"

mkdir -p "$LOG_DIR" "$STATUS_DIR"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "guard_already_running"
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
echo "$$" > "$STATUS_DIR/real_ovon_smoke_guard.pid"

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "$processes" && "$memory" -lt 1536 && "$utilization" -lt 5 ]]
}

# Wait at most six hours.  Never terminate, pause, or signal other GPU jobs.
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
        --steps 2 \
        --eval-every 1 \
        --train-decisions-per-scene 1 \
        --validation-decisions 2 \
        --output-dir "$OUTPUT_DIR" >"$LOG_FILE" 2>&1
      echo "smoke_complete"
      exit 0
    fi
  fi
  sleep 60
done

echo "gpu_not_idle_before_timeout"
exit 2
