#!/usr/bin/env bash
set -euo pipefail

# Strictly independent PTv3/Sonata validation. No MTU3D or fusion entry point
# is imported or executed by this launcher.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
SCENE_ROOT="${PTV3_SCENE_ROOT:-$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-$ROOT/runtime/ptv3/checkpoints/sonata.pth}"
EXPECTED_SHA="${PTV3_SONATA_SHA256:-c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50}"
STATUS_DIR="$ROOT/runtime/ptv3/status"
GPU_INDEX="${PTV3_REPRESENTATION_GPU_INDEX:-0}"
SMOKE="${PTV3_REPRESENTATION_SMOKE_STATUS:-$STATUS_DIR/ptv3_representation_smoke_3scene.json}"
FORMAL="${PTV3_REPRESENTATION_FORMAL_STATUS:-$STATUS_DIR/ptv3_representation_formal_17scene.json}"

mkdir -p "$STATUS_DIR"
cd "$ROOT"

gpu_sample() {
  local memory utilization processes
  memory="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
  utilization="$(nvidia-smi -i "$GPU_INDEX" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')"
  processes="$(nvidia-smi -i "$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d' | wc -l)"
  if (( processes != 0 || memory >= 1536 || utilization >= 5 )); then
    echo "GPU${GPU_INDEX} is not eligible: compute=$processes memory_mib=$memory utilization=$utilization" >&2
    return 1
  fi
}

gpu_sample
sleep 31
gpu_sample

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
# The migrated prefix still contains a legacy editable-install finder pointing
# at the old L40S path. Prepending the migrated Sonata source is the verified
# H800 setup contract and bypasses that stale finder without mutating the env.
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

if ! result_passed "$SMOKE"; then
  echo "PTv3 representation smoke gate failed; formal validation is blocked" >&2
  exit 2
fi

if ! result_passed "$FORMAL"; then
  "$PYTHON" scripts/validate_sonata_ptv3_representation_h800.py \
    --scene-root "$SCENE_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --expected-checkpoint-sha256 "$EXPECTED_SHA" \
    --output "$FORMAL"
fi

result_passed "$FORMAL"
