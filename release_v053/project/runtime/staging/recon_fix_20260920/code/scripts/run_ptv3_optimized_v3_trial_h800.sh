#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
STATUS_ROOT="${RUNTIME_ROOT}/status"
LOG_ROOT="${RUNTIME_ROOT}/logs"

TRIAL_NAME="${PTV3_OPT_TRIAL_NAME:?PTV3_OPT_TRIAL_NAME is required}"
GPU_INDEX="${PTV3_OPT_GPU_INDEX:?PTV3_OPT_GPU_INDEX is required}"
SEED="${PTV3_OPT_SEED:-42}"
INITIAL_FUSION_SCALE="${PTV3_OPT_INITIAL_FUSION_SCALE:-0.35}"
RAW_AUX_WEIGHT="${PTV3_OPT_RAW_AUX_WEIGHT:-1.0}"
ADAPTER_LR="${PTV3_OPT_ADAPTER_LR:-3e-4}"
GATE_LR="${PTV3_OPT_GATE_LR:-1e-3}"
STEPS="${PTV3_OPT_STEPS:-1088}"
EVAL_EVERY="${PTV3_OPT_EVAL_EVERY:-272}"
TRAIN_DECISIONS="${PTV3_OPT_TRAIN_DECISIONS:-64}"
SELECTION_DECISIONS="${PTV3_OPT_SELECTION_DECISIONS:-0}"
CALIBRATION_DECISIONS="${PTV3_OPT_CALIBRATION_DECISIONS:-0}"
CHECKPOINT_SELECTION_OBJECTIVE="${PTV3_OPT_CHECKPOINT_SELECTION_OBJECTIVE:-accuracy_lexicographic}"
VALIDATION_DECISIONS="${PTV3_OPT_VALIDATION_DECISIONS:-64}"
VALIDATION_DECISION_OFFSET="${PTV3_OPT_VALIDATION_DECISION_OFFSET:-0}"
ENABLE_SPATIAL_RESIDUAL="${PTV3_OPT_ENABLE_SPATIAL_RESIDUAL:-0}"
ENABLE_GLOBAL_SEMANTIC_RESIDUAL="${PTV3_OPT_ENABLE_GLOBAL_SEMANTIC_RESIDUAL:-0}"
GLOBAL_SEMANTIC_GROUND_ONLY="${PTV3_OPT_GLOBAL_SEMANTIC_GROUND_ONLY:-0}"
SPATIAL_DECISION_RESIDUAL_ONLY="${PTV3_OPT_SPATIAL_DECISION_RESIDUAL_ONLY:-0}"
GLOBAL_SEMANTIC_BOTTLENECK_SIZE="${PTV3_OPT_GLOBAL_SEMANTIC_BOTTLENECK_SIZE:-128}"
GROUND_LISTWISE_WEIGHT="${PTV3_OPT_GROUND_LISTWISE_WEIGHT:-0}"
GROUND_BCE_WEIGHT="${PTV3_OPT_GROUND_BCE_WEIGHT:-1}"
DECISION_LOSS_WEIGHT="${PTV3_OPT_DECISION_LOSS_WEIGHT:-1}"
POINT_TOKEN_COUNT="${PTV3_OPT_POINT_TOKEN_COUNT:-64}"
SPATIAL_RESIDUAL_TOKEN_COUNT="${PTV3_OPT_SPATIAL_RESIDUAL_TOKEN_COUNT:-0}"
POINT_ABLATION="${PTV3_OPT_POINT_ABLATION:-full}"
DISABLE_POINT_MEMORY_APPEND="${PTV3_OPT_DISABLE_POINT_MEMORY_APPEND:-0}"
LOCAL_SPATIAL_DECISION_ONLY="${PTV3_OPT_LOCAL_SPATIAL_DECISION_ONLY:-0}"
SKIP_SMOKE_GATE="${PTV3_OPT_SKIP_SMOKE_GATE:-0}"
LOAD_ADAPTER="${PTV3_OPT_LOAD_ADAPTER:-}"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-31}"
ALLOW_ZERO_UTIL_SHARED="${PTV3_ALLOW_ZERO_UTIL_SHARED:-0}"
SHARED_MAX_MEMORY_MIB="${PTV3_SHARED_MAX_MEMORY_MIB:-4096}"

case "${TRIAL_NAME}" in
  *[!a-zA-Z0-9_.-]*) echo "invalid_trial_name"; exit 2 ;;
esac
if ((GPU_INDEX < 0 || GPU_INDEX > 7)); then echo "invalid_gpu_index"; exit 2; fi
case "${POINT_ABLATION}" in
  full|no_confidence|geometry_only|no_point_signal|shuffled_positions) ;;
  *) echo "invalid_point_ablation:${POINT_ABLATION}"; exit 2 ;;
esac
case "${ALLOW_ZERO_UTIL_SHARED}" in
  0|1) ;;
  *) echo "invalid_allow_zero_util_shared:${ALLOW_ZERO_UTIL_SHARED}"; exit 2 ;;
esac
case "${CHECKPOINT_SELECTION_OBJECTIVE}" in
  accuracy_lexicographic|loss_then_accuracy) ;;
  *) echo "invalid_checkpoint_selection_objective:${CHECKPOINT_SELECTION_OBJECTIVE}"; exit 2 ;;
esac

EXPERIMENT_ROOT="${RUNTIME_ROOT}/optimized_v3_trials/${TRIAL_NAME}"
RESULT="${EXPERIMENT_ROOT}/result.json"
SUMMARY="${STATUS_ROOT}/optimized_v3_trial_${TRIAL_NAME}.json"
LOCK_DIR="${STATUS_ROOT}/optimized_v3_trial_${TRIAL_NAME}.lock"
PID_FILE="${STATUS_ROOT}/optimized_v3_trial_${TRIAL_NAME}.pid"
RESERVATION="${STATUS_ROOT}/optimized_v3_trial_${TRIAL_NAME}_gpu_reservation.json"
LOG="${LOG_ROOT}/optimized_v3_trial_${TRIAL_NAME}.log"

MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
TRAIN_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
VAL_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
PREFLIGHT="${PTV3_CORRECTED_INTERFACE_PREFLIGHT:-${STATUS_ROOT}/ptv3_corrected_interface_preflight.json}"
SMOKE_RESULT="${PTV3_OPT_SMOKE_RESULT:-${RUNTIME_ROOT}/optimized_v3_auxgate_pilot/smoke_seed42/result.json}"
MTU3D_ROOT="${PTV3_MTU3D_ROOT:-${RUNTIME_ROOT}/MTU3D-src/MTU3D-main}"
MTU3D_CHECKPOINT="${PTV3_MTU3D_CHECKPOINT:-${PROJECT_ROOT}/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin}"
SONATA_CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-${RUNTIME_ROOT}/checkpoints/sonata.pth}"
TOKENIZER="${PTV3_TOKENIZER:-${RUNTIME_ROOT}/tokenizers/clip-vit-large-patch14}"

mkdir -p "${STATUS_ROOT}" "${LOG_ROOT}" "$(dirname "${EXPERIMENT_ROOT}")"
if [[ -s "${SUMMARY}" && -s "${RESULT}" ]]; then
  echo "optimized_v3_trial_already_complete:${TRIAL_NAME}"
  exit 0
fi
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "optimized_v3_trial_already_running:${TRIAL_NAME}"
  exit 0
fi
trap 'rm -f "${RESERVATION}"; rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"

# Do not spend additional GPUs until the common deterministic smoke gate passes.
if [[ "${SKIP_SMOKE_GATE}" == "0" ]]; then
  for _ in $(seq 1 180); do
    [[ -s "${SMOKE_RESULT}" ]] && break
    sleep 10
  done
  [[ -s "${SMOKE_RESULT}" ]] || { echo "optimized_v3_smoke_wait_timeout"; exit 3; }
elif [[ "${SKIP_SMOKE_GATE}" != "1" ]]; then
  echo "invalid_skip_smoke_gate:${SKIP_SMOKE_GATE}"
  exit 2
fi

"${PYTHON}" - "${PREFLIGHT}" "${SMOKE_RESULT}" "${SKIP_SMOKE_GATE}" <<'PY'
import json
import sys

p = json.load(open(sys.argv[1]))
assert p["status"] == "ready" and p["training_allowed"] is True
assert p["train_ready_count"] == 17 and p["validation_ready_count"] == 5
if sys.argv[3] == "0":
    s = json.load(open(sys.argv[2]))
    assert s["status"] == "passed"
    assert s["initial_repeat_max_abs_drift"] <= s["loss_selection_margin"]
    assert not s["frozen_gradient_seen"]
    assert s["navigation_parameters_bitwise_unchanged"]
    assert s["sonata_backbone_parameters_bitwise_unchanged"]
print("optimized_v3_trial_prerequisites_verified")
PY

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi -i "${GPU_INDEX}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "${ALLOW_ZERO_UTIL_SHARED}" == "1" ]]; then
    # Explicit shared-GPU mode: existing compute contexts are allowed only
    # while the device is completely idle and has ample free memory.
    [[ "${memory}" -lt "${SHARED_MAX_MEMORY_MIB}" && "${utilization}" -eq 0 ]]
  else
    [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
  fi
}

for _ in $(seq 1 720); do
  if gpu_idle_once; then
    sleep "${IDLE_CONFIRM_SECONDS}"
    if gpu_idle_once; then break; fi
  fi
  sleep 60
done
gpu_idle_once || { echo "optimized_v3_trial_gpu_idle_timeout:${GPU_INDEX}"; exit 6; }

"${PYTHON}" - "${RESERVATION}" "${GPU_INDEX}" "$$" "${TRIAL_NAME}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "gpu": int(sys.argv[2]),
    "launcher_pid": int(sys.argv[3]),
    "purpose": "optimized_v3_hyperparameter_trial",
    "trial": sys.argv[4],
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY

mkdir -p "${EXPERIMENT_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export PATH="${RUNTIME_ROOT}/conda_env/bin:${PATH}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/conda_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${RUNTIME_ROOT}/hf_home"
export TORCH_HOME="${RUNTIME_ROOT}/torch_home"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "${PROJECT_ROOT}"

SPATIAL_ARGS=()
if [[ "${ENABLE_SPATIAL_RESIDUAL}" == "1" ]]; then
  SPATIAL_ARGS+=(--enable-spatial-residual)
elif [[ "${ENABLE_SPATIAL_RESIDUAL}" != "0" ]]; then
  echo "invalid_enable_spatial_residual:${ENABLE_SPATIAL_RESIDUAL}"
  exit 2
fi
SEMANTIC_ARGS=()
if [[ "${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}" == "1" ]]; then
  SEMANTIC_ARGS+=(--enable-global-semantic-residual)
elif [[ "${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}" != "0" ]]; then
  echo "invalid_enable_global_semantic_residual:${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}"
  exit 2
fi
GROUND_ONLY_ARGS=()
if [[ "${GLOBAL_SEMANTIC_GROUND_ONLY}" == "1" ]]; then
  [[ "${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}" == "1" ]] || {
    echo "global_semantic_ground_only_requires_global_semantic_residual"
    exit 2
  }
  GROUND_ONLY_ARGS+=(--global-semantic-ground-only)
elif [[ "${GLOBAL_SEMANTIC_GROUND_ONLY}" != "0" ]]; then
  echo "invalid_global_semantic_ground_only:${GLOBAL_SEMANTIC_GROUND_ONLY}"
  exit 2
fi
SPATIAL_DECISION_ONLY_ARGS=()
if [[ "${SPATIAL_DECISION_RESIDUAL_ONLY}" == "1" ]]; then
  [[ "${ENABLE_SPATIAL_RESIDUAL}" == "1" ]] || {
    echo "spatial_decision_residual_only_requires_spatial_residual"
    exit 2
  }
  [[ "${GLOBAL_SEMANTIC_GROUND_ONLY}" == "0" ]] || {
    echo "spatial_decision_residual_only_conflicts_with_global_ground_only"
    exit 2
  }
  SPATIAL_DECISION_ONLY_ARGS+=(--spatial-decision-residual-only)
elif [[ "${SPATIAL_DECISION_RESIDUAL_ONLY}" != "0" ]]; then
  echo "invalid_spatial_decision_residual_only:${SPATIAL_DECISION_RESIDUAL_ONLY}"
  exit 2
fi
POINT_MEMORY_ARGS=()
if [[ "${DISABLE_POINT_MEMORY_APPEND}" == "1" ]]; then
  [[ "${ENABLE_SPATIAL_RESIDUAL}" == "1" || "${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}" == "1" ]] || {
    echo "point_memory_append_disable_requires_point_residual"
    exit 2
  }
  POINT_MEMORY_ARGS+=(--disable-point-memory-append)
elif [[ "${DISABLE_POINT_MEMORY_APPEND}" != "0" ]]; then
  echo "invalid_disable_point_memory_append:${DISABLE_POINT_MEMORY_APPEND}"
  exit 2
fi
LOCAL_DECISION_ARGS=()
if [[ "${LOCAL_SPATIAL_DECISION_ONLY}" == "1" ]]; then
  [[ "${ENABLE_SPATIAL_RESIDUAL}" == "1" ]] || {
    echo "local_spatial_decision_requires_spatial_residual"
    exit 2
  }
  LOCAL_DECISION_ARGS+=(--local-spatial-decision-only)
elif [[ "${LOCAL_SPATIAL_DECISION_ONLY}" != "0" ]]; then
  echo "invalid_local_spatial_decision_only:${LOCAL_SPATIAL_DECISION_ONLY}"
  exit 2
fi
LOAD_ADAPTER_ARGS=()
if [[ -n "${LOAD_ADAPTER}" ]]; then
  LOAD_ADAPTER_ARGS+=(--load-adapter "${LOAD_ADAPTER}")
fi

"${PYTHON}" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
  --project-root "${PROJECT_ROOT}" \
  --mtu3d-root "${MTU3D_ROOT}" \
  --checkpoint "${MTU3D_CHECKPOINT}" \
  --sonata-checkpoint "${SONATA_CHECKPOINT}" \
  --tokenizer "${TOKENIZER}" \
  --alignment-manifest "${MANIFEST}" \
  --reconstruction-root "${TRAIN_ROOT}" \
  --validation-reconstruction-root "${VAL_ROOT}" \
  --steps "${STEPS}" \
  --eval-every "${EVAL_EVERY}" \
  --train-decisions-per-scene "${TRAIN_DECISIONS}" \
  --selection-decisions-per-scene "${SELECTION_DECISIONS}" \
  --calibration-decisions-per-scene "${CALIBRATION_DECISIONS}" \
  --checkpoint-selection-objective "${CHECKPOINT_SELECTION_OBJECTIVE}" \
  --validation-decisions "${VALIDATION_DECISIONS}" \
  --validation-decision-offset "${VALIDATION_DECISION_OFFSET}" \
  --seed "${SEED}" \
  --point-ablation "${POINT_ABLATION}" \
  --adapter-lr "${ADAPTER_LR}" \
  --gate-lr "${GATE_LR}" \
  --initial-fusion-scale "${INITIAL_FUSION_SCALE}" \
  --raw-fused-aux-loss-weight "${RAW_AUX_WEIGHT}" \
  --ground-listwise-loss-weight "${GROUND_LISTWISE_WEIGHT}" \
  --ground-bce-loss-weight "${GROUND_BCE_WEIGHT}" \
  --decision-loss-weight "${DECISION_LOSS_WEIGHT}" \
  --point-token-count "${POINT_TOKEN_COUNT}" \
  --spatial-residual-token-count "${SPATIAL_RESIDUAL_TOKEN_COUNT}" \
  --global-semantic-bottleneck-size "${GLOBAL_SEMANTIC_BOTTLENECK_SIZE}" \
  "${SPATIAL_ARGS[@]}" \
  "${SEMANTIC_ARGS[@]}" \
  "${GROUND_ONLY_ARGS[@]}" \
  "${SPATIAL_DECISION_ONLY_ARGS[@]}" \
  "${POINT_MEMORY_ARGS[@]}" \
  "${LOCAL_DECISION_ARGS[@]}" \
  "${LOAD_ADAPTER_ARGS[@]}" \
  --evaluation-fusion-scale 0.10 \
  --evaluation-fusion-scale 0.20 \
  --evaluation-fusion-scale 0.35 \
  --evaluation-fusion-scale 0.50 \
  --evaluation-fusion-scale 0.75 \
  --output-dir "${EXPERIMENT_ROOT}" >"${LOG}" 2>&1

"${PYTHON}" - "${RESULT}" "${SUMMARY}" "${TRIAL_NAME}" "${SEED}" "${INITIAL_FUSION_SCALE}" "${RAW_AUX_WEIGHT}" "${ADAPTER_LR}" "${GATE_LR}" "${ENABLE_SPATIAL_RESIDUAL}" "${GROUND_LISTWISE_WEIGHT}" "${GROUND_BCE_WEIGHT}" "${DECISION_LOSS_WEIGHT}" "${POINT_TOKEN_COUNT}" "${SPATIAL_RESIDUAL_TOKEN_COUNT}" "${POINT_ABLATION}" "${DISABLE_POINT_MEMORY_APPEND}" "${LOCAL_SPATIAL_DECISION_ONLY}" "${ENABLE_GLOBAL_SEMANTIC_RESIDUAL}" "${SELECTION_DECISIONS}" "${CALIBRATION_DECISIONS}" "${CHECKPOINT_SELECTION_OBJECTIVE}" "${GLOBAL_SEMANTIC_GROUND_ONLY}" "${VALIDATION_DECISION_OFFSET}" "${GLOBAL_SEMANTIC_BOTTLENECK_SIZE}" "${SPATIAL_DECISION_RESIDUAL_ONLY}" <<'PY'
import json
import sys
from pathlib import Path

r = json.load(open(sys.argv[1]))
assert r["status"] == "passed"
assert r["initial_repeat_max_abs_drift"] <= r["loss_selection_margin"]
assert not r["frozen_gradient_seen"]
assert r["navigation_parameters_bitwise_unchanged"]
assert r["sonata_backbone_parameters_bitwise_unchanged"]
assert r["seed"] == int(sys.argv[4])
assert r["spatial_residual_enabled"] is (sys.argv[9] == "1")
assert r["ground_listwise_loss_weight"] == float(sys.argv[10])
assert r["ground_bce_loss_weight"] == float(sys.argv[11])
assert r["decision_loss_weight"] == float(sys.argv[12])
assert r["point_token_count"] == int(sys.argv[13])
expected_spatial_tokens = int(sys.argv[14]) or int(sys.argv[13])
assert r["spatial_residual_token_count"] == expected_spatial_tokens
assert r["point_ablation"] == sys.argv[15]
assert r["point_memory_append_enabled"] is (sys.argv[16] == "0")
assert r["local_spatial_decision_only"] is (sys.argv[17] == "1")
assert r["global_semantic_residual_enabled"] is (sys.argv[18] == "1")
assert r["decision_split_audit"]["checkpoint_selection_per_scene"] == int(sys.argv[19])
assert r["decision_split_audit"]["calibration_per_scene"] == int(sys.argv[20])
assert r["checkpoint_selection_objective"] == sys.argv[21]
assert r["global_semantic_ground_only"] is (sys.argv[22] == "1")
assert r["validation_decision_offset"] == int(sys.argv[23])
assert r["global_semantic_bottleneck_size"] == int(sys.argv[24])
assert r["spatial_decision_residual_only"] is (sys.argv[25] == "1")

baseline = r["best_validation"]["aggregate"]["baseline"]
fused = r["best_validation"]["aggregate"]["fused"]
scales = {
    scale: metrics["aggregate"]["fused"]
    for scale, metrics in r["fusion_scale_sweep"].items()
}
best_scale, best_metrics = min(
    scales.items(), key=lambda item: item[1]["mean_loss"]
)
payload = {
    "schema": "nav3r-ptv3-optimized-v3-trial/v1",
    "status": "complete",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "trial": sys.argv[3],
    "seed": int(sys.argv[4]),
    "point_ablation": sys.argv[15],
    "hyperparameters": {
        "initial_fusion_scale": float(sys.argv[5]),
        "raw_fused_aux_loss_weight": float(sys.argv[6]),
        "adapter_lr": float(sys.argv[7]),
        "gate_lr": float(sys.argv[8]),
        "spatial_residual_enabled": sys.argv[9] == "1",
        "ground_listwise_loss_weight": float(sys.argv[10]),
        "ground_bce_loss_weight": float(sys.argv[11]),
        "decision_loss_weight": float(sys.argv[12]),
        "point_token_count": int(sys.argv[13]),
        "spatial_residual_token_count": expected_spatial_tokens,
        "point_memory_append_enabled": sys.argv[16] == "0",
        "local_spatial_decision_only": sys.argv[17] == "1",
        "global_semantic_residual_enabled": sys.argv[18] == "1",
        "selection_decisions_per_scene": int(sys.argv[19]),
        "calibration_decisions_per_scene": int(sys.argv[20]),
        "checkpoint_selection_objective": sys.argv[21],
        "global_semantic_ground_only": sys.argv[22] == "1",
        "validation_decision_offset": int(sys.argv[23]),
        "global_semantic_bottleneck_size": int(sys.argv[24]),
        "spatial_decision_residual_only": sys.argv[25] == "1",
        "steps": r["steps"],
    },
    "spatial_residual_audit": r.get("spatial_residual_audit"),
    "global_semantic_residual_audit": r.get("global_semantic_residual_audit"),
    "semantic_fusion_gate_selected_checkpoint": r.get(
        "semantic_fusion_gate_selected_checkpoint"
    ),
    "spatial_fusion_gate_selected_checkpoint": r.get(
        "spatial_fusion_gate_selected_checkpoint"
    ),
    "baseline": baseline,
    "learned_gate_fused": fused,
    "best_evaluation_scale": float(best_scale),
    "best_scale_metrics": best_metrics,
    "fusion_gate_first": r["fusion_gate_first"],
    "fusion_gate_last": r["fusion_gate_last"],
    "best_step": r["best_step"],
    "decision_split_audit": r["decision_split_audit"],
    "validation_split_audit": r["validation_split_audit"],
    "validation_scenes": r["validation_scenes"],
    "logit_calibration": r["logit_calibration"],
    "uncalibrated_learned_gate_fused": r["uncalibrated_final_validation"]["aggregate"]["fused"],
    "sr_spl_claim_allowed": False,
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "optimized_v3_trial_complete:${TRIAL_NAME}"
