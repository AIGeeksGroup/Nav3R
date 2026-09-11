#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
PYTHON="${PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
PRECOMPUTE_STATUS="${PTV3_PRECOMPUTE_STATUS:-${RUNTIME_ROOT}/status/expanded_scene_precompute_final.json}"
EXPERIMENT_ROOT="${PTV3_EXPERIMENT_ROOT:-${RUNTIME_ROOT}/expanded_17x32_5x64}"
VALIDATION_RECON_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_geometry_path/scans_train}"
TRAIN_RECON_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d/scans_train}"
MTU3D_ROOT="${PTV3_MTU3D_ROOT:-${RUNTIME_ROOT}/MTU3D-src/MTU3D-main}"
MTU3D_CHECKPOINT="${PTV3_MTU3D_CHECKPOINT:-${PROJECT_ROOT}/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin}"
SONATA_CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-${RUNTIME_ROOT}/checkpoints/sonata.pth}"
TOKENIZER="${PTV3_TOKENIZER:-${RUNTIME_ROOT}/tokenizers/clip-vit-large-patch14}"
GPU_INDEX="${PTV3_GPU_INDEX:-0}"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-8}"
STATUS_DIR="${RUNTIME_ROOT}/status"
LOG_DIR="${RUNTIME_ROOT}/logs"
STATUS="${STATUS_DIR}/expanded_multiscene_experiments.json"
LOCK_DIR="${STATUS_DIR}/expanded_multiscene_experiments.lock"

mkdir -p "${STATUS_DIR}" "${LOG_DIR}" "${EXPERIMENT_ROOT}"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "expanded_multiscene_guard_already_running"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" > "${STATUS_DIR}/expanded_multiscene_experiments.pid"

[[ -s "${MANIFEST}" ]] || { echo "final_manifest_missing"; exit 2; }
[[ -s "${PRECOMPUTE_STATUS}" ]] || { echo "precompute_status_missing"; exit 3; }
[[ -d "${MTU3D_ROOT}" ]] || { echo "mtu3d_root_missing"; exit 7; }
[[ -s "${MTU3D_CHECKPOINT}" ]] || { echo "mtu3d_checkpoint_missing"; exit 8; }
[[ -s "${SONATA_CHECKPOINT}" ]] || { echo "sonata_checkpoint_missing"; exit 9; }
[[ -d "${TOKENIZER}" ]] || { echo "tokenizer_missing"; exit 10; }
"${PYTHON}" - "${MANIFEST}" "${PRECOMPUTE_STATUS}" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
status = json.load(open(sys.argv[2]))
assert manifest["leakage_check_passed"]
assert len(manifest["selected_train_scene_ids"]) == 17
assert len(manifest["validation_scene_ids"]) == 5
assert not set(manifest["selected_train_scene_ids"]) & set(manifest["validation_scene_ids"])
assert status["status"] == "complete"
assert status["train_scene_count"] == 17
assert status["validation_scene_count"] == 5
assert all(scene["alignment_rmse_m"] <= 0.25 for scene in status["scenes"])
assert all(
    scene["role"] != "validation" or scene["frame_selection"] == "geometry_path"
    for scene in status["scenes"]
)
print("frozen_inputs_verified")
PY

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi -i "${GPU_INDEX}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

wait_for_idle_gpu() {
  for _ in $(seq 1 720); do
    if gpu_idle_once; then
      sleep "${IDLE_CONFIRM_SECONDS}"
      if gpu_idle_once; then
        return 0
      fi
    fi
    sleep 60
  done
  return 1
}

verify_result() {
  local result="$1"
  "${PYTHON}" - "${result}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["status"] == "passed"
assert r["initial_repeat_max_abs_drift"] <= r["loss_selection_margin"]
assert not r["frozen_gradient_seen"]
assert r["navigation_parameters_bitwise_unchanged"]
assert r["sonata_backbone_parameters_bitwise_unchanged"]
assert r["closed_loop_navigation_claim_allowed"] is False
assert r["sr_spl_claim_allowed"] is False
print("result_verified", r["seed"], r["point_ablation"], r["best_step"])
PY
}

run_job() {
  local name="$1" seed="$2" ablation="$3" steps="$4" eval_every="$5" train_per_scene="$6" val_per_scene="$7"
  local output="${EXPERIMENT_ROOT}/${name}"
  local result="${output}/result.json"
  local log="${LOG_DIR}/expanded_${name}.log"
  if [[ -s "${result}" ]]; then
    verify_result "${result}"
    return 0
  fi
  if [[ -d "${output}" ]] && find "${output}" -mindepth 1 -print -quit | grep -q .; then
    echo "nonempty_output_without_result:${output}"
    return 5
  fi
  wait_for_idle_gpu || { echo "gpu_idle_timeout:${name}"; return 6; }
  cd "${PROJECT_ROOT}"
  export PATH="${RUNTIME_ROOT}/conda_env/bin:${PATH}"
  export LD_LIBRARY_PATH="${RUNTIME_ROOT}/conda_env/lib:${LD_LIBRARY_PATH:-}"
  export HF_HOME="${RUNTIME_ROOT}/hf_home"
  export TORCH_HOME="${RUNTIME_ROOT}/torch_home"
  export CUBLAS_WORKSPACE_CONFIG=:4096:8
  "${PYTHON}" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
    --project-root "${PROJECT_ROOT}" \
    --mtu3d-root "${MTU3D_ROOT}" \
    --checkpoint "${MTU3D_CHECKPOINT}" \
    --sonata-checkpoint "${SONATA_CHECKPOINT}" \
    --tokenizer "${TOKENIZER}" \
    --alignment-manifest "${MANIFEST}" \
    --reconstruction-root "${TRAIN_RECON_ROOT}" \
    --validation-reconstruction-root "${VALIDATION_RECON_ROOT}" \
    --steps "${steps}" \
    --eval-every "${eval_every}" \
    --train-decisions-per-scene "${train_per_scene}" \
    --validation-decisions "${val_per_scene}" \
    --seed "${seed}" \
    --point-ablation "${ablation}" \
    --output-dir "${output}" >"${log}" 2>&1
  verify_result "${result}"
}

# Deterministic end-to-end gate across all 17 train and 5 validation scenes.
run_job smoke_seed42 42 full 2 1 2 4

# Main three-seed reproducibility panel.  Every run sees the same balanced
# 17x32 training decisions and 5x64 held-out validation decisions.
run_job full_seed42 42 full 544 136 32 64
run_job full_seed123 123 full 544 136 32 64
run_job full_seed777 777 full 544 136 32 64

# Seed-matched point-information ablations.  The frozen MTU3D baseline is also
# evaluated inside every run, so it is already a no-point reference.
run_job no_confidence_seed42 42 no_confidence 544 136 32 64
run_job shuffled_positions_seed42 42 shuffled_positions 544 136 32 64

"${PYTHON}" - "${MANIFEST}" "${EXPERIMENT_ROOT}" "${STATUS}" <<'PY'
import hashlib, json, sys
from pathlib import Path
manifest, root, status = map(Path, sys.argv[1:])
names = [
    "smoke_seed42", "full_seed42", "full_seed123", "full_seed777",
    "no_confidence_seed42", "shuffled_positions_seed42",
]
jobs = []
for name in names:
    result_path = root / name / "result.json"
    result = json.loads(result_path.read_text())
    jobs.append({
        "name": name,
        "result": str(result_path),
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        "seed": result["seed"],
        "point_ablation": result["point_ablation"],
        "best_step": result["best_step"],
        "metrics": result["best_validation"]["aggregate"],
    })
payload = {
    "schema": "nav3r-ptv3-expanded-multiscene-experiments/v1",
    "status": "complete",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "alignment_manifest": str(manifest),
    "alignment_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    "jobs": jobs,
    "sr_spl_claim_allowed": False,
}
status.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY

echo "expanded_multiscene_experiments_complete"
