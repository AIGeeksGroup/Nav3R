#!/usr/bin/env bash
set -euo pipefail

# Revalidate the frozen Sonata/PTv3 representation after changing only the
# deterministic spatial token pooling policy.  Results are versioned so the
# previously accepted production-source gate remains immutable evidence.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
GPU_INDEX="${PTV3_GATE_GPU_INDEX:-0}"
SCENE_ROOT="${PTV3_SCENE_ROOT:-$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-$ROOT/runtime/ptv3/checkpoints/sonata.pth}"
EXPECTED_SHA="${PTV3_SONATA_SHA256:-c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50}"
STATUS_DIR="$ROOT/runtime/ptv3/status"
SMOKE="$STATUS_DIR/ptv3_representation_morton_v2_smoke_3scene.json"
FORMAL="$STATUS_DIR/ptv3_representation_morton_v2_formal_17scene.json"
LOCK="$STATUS_DIR/ptv3_representation_morton_v2.lock"

if ((GPU_INDEX < 0 || GPU_INDEX > 7)); then
  echo "invalid_gpu_index:$GPU_INDEX" >&2
  exit 2
fi
mkdir -p "$STATUS_DIR"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "ptv3_representation_morton_v2_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT
cd "$ROOT"

gpu_idle_once() {
  local memory utilization processes
  memory="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  utilization="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
  processes="$(nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d' | wc -l)"
  (( processes == 0 && memory < 1536 && utilization < 5 ))
}

gpu_idle_once
sleep 31
gpu_idle_once

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONPATH="$ROOT:$ROOT/runtime/ptv3/sonata${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ROOT/runtime/ptv3/huggingface"
export TORCH_HOME="$ROOT/runtime/ptv3/torch_cache"
VALIDATOR_SHA="$(sha256sum scripts/validate_sonata_ptv3_representation_h800.py | awk '{print $1}')"
ENCODER_SHA="$(sha256sum nav3r/integration/ptv3_token_encoder.py | awk '{print $1}')"

result_passed() {
  "$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); i=d.get("implementation",{}); print(d.get("status") == "passed" and i.get("validator_source_sha256") == sys.argv[2] and i.get("encoder_source_sha256") == sys.argv[3])' "$1" "$VALIDATOR_SHA" "$ENCODER_SHA" 2>/dev/null | grep -qx True
}

if ! result_passed "$SMOKE"; then
  "$PYTHON" scripts/validate_sonata_ptv3_representation_h800.py \
    --scene-root "$SCENE_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$EXPECTED_SHA" \
    --scene-limit 3 \
    --output "$SMOKE"
fi
result_passed "$SMOKE" || {
  echo "PTv3 Morton representation smoke failed; formal is blocked" >&2
  exit 3
}

if ! result_passed "$FORMAL"; then
  "$PYTHON" scripts/validate_sonata_ptv3_representation_h800.py \
    --scene-root "$SCENE_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$EXPECTED_SHA" \
    --output "$FORMAL"
fi
result_passed "$FORMAL"
echo "ptv3_representation_morton_v2_passed"
