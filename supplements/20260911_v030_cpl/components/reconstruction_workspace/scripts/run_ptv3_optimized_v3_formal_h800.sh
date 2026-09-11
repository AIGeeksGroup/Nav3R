#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
STATUS_ROOT="${RUNTIME_ROOT}/status"
LOG_ROOT="${RUNTIME_ROOT}/logs"
EXPERIMENT_ROOT="${PTV3_OPT_FORMAL_ROOT:-${RUNTIME_ROOT}/optimized_v3_formal}"
SELECTION="${PTV3_OPT_SELECTION:-${STATUS_ROOT}/optimized_v3_selected_config.json}"
LOCK_DIR="${STATUS_ROOT}/optimized_v3_formal.lock"
PID_FILE="${STATUS_ROOT}/optimized_v3_formal.pid"
RESERVATION="${STATUS_ROOT}/optimized_v3_formal_gpu_reservation.json"
SUMMARY="${STATUS_ROOT}/optimized_v3_formal_summary.json"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-31}"

MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
TRAIN_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
VAL_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
PREFLIGHT="${PTV3_CORRECTED_INTERFACE_PREFLIGHT:-${STATUS_ROOT}/ptv3_corrected_interface_preflight.json}"
MTU3D_ROOT="${PTV3_MTU3D_ROOT:-${RUNTIME_ROOT}/MTU3D-src/MTU3D-main}"
MTU3D_CHECKPOINT="${PTV3_MTU3D_CHECKPOINT:-${PROJECT_ROOT}/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin}"
SONATA_CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-${RUNTIME_ROOT}/checkpoints/sonata.pth}"
TOKENIZER="${PTV3_TOKENIZER:-${RUNTIME_ROOT}/tokenizers/clip-vit-large-patch14}"

mkdir -p "${STATUS_ROOT}" "${LOG_ROOT}" "${EXPERIMENT_ROOT}"
if [[ -s "${SUMMARY}" ]]; then
  echo "optimized_v3_formal_already_complete"
  exit 0
fi
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "optimized_v3_formal_already_running"
  exit 0
fi
trap 'rm -f "${RESERVATION}"; rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"

eval "$("${PYTHON}" - "${PREFLIGHT}" "${SELECTION}" <<'PY'
import json
import shlex
import sys

p = json.load(open(sys.argv[1]))
s = json.load(open(sys.argv[2]))
assert p["status"] == "ready" and p["training_allowed"] is True
assert p["train_ready_count"] == 17 and p["validation_ready_count"] == 5
assert s["status"] == "selected" and s["formal_multiseed_allowed"] is True
for key in (
    "initial_fusion_scale", "raw_fused_aux_loss_weight", "adapter_lr",
    "gate_lr", "steps", "eval_every", "train_decisions_per_scene",
    "validation_decisions", "calibrated_fusion_scale",
):
    print(f"{key.upper()}={shlex.quote(str(s[key]))}")
PY
)"
if [[ "${RAW_FUSED_AUX_LOSS_WEIGHT}" == "0" || "${RAW_FUSED_AUX_LOSS_WEIGHT}" == "0.0" ]]; then
  AUX_ABLATION_WEIGHT="1.0"
else
  AUX_ABLATION_WEIGHT="0.0"
fi

gpu_idle_once() {
  local gpu="$1" processes memory utilization
  processes="$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${gpu}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

select_idle_gpus() {
  local needed="$1" first=() second=() gpu
  for gpu in $(seq 0 7); do
    if gpu_idle_once "${gpu}"; then first+=("${gpu}"); fi
  done
  ((${#first[@]} >= needed)) || return 1
  sleep "${IDLE_CONFIRM_SECONDS}"
  for gpu in "${first[@]}"; do
    if gpu_idle_once "${gpu}"; then second+=("${gpu}"); fi
    ((${#second[@]} == needed)) && break
  done
  ((${#second[@]} == needed)) || return 1
  printf '%s\n' "${second[@]}"
}

wait_for_gpus() {
  local needed="$1" values=""
  for _ in $(seq 1 720); do
    if values="$(select_idle_gpus "${needed}")"; then
      printf '%s\n' "${values}"
      return 0
    fi
    sleep 60
  done
  return 1
}

verify_result() {
  "${PYTHON}" - "$1" "$2" <<'PY'
import json
import math
import sys

r = json.load(open(sys.argv[1]))
assert r["status"] == "passed"
assert r["initial_repeat_max_abs_drift"] <= r["loss_selection_margin"]
assert not r["frozen_gradient_seen"]
assert r["navigation_parameters_bitwise_unchanged"]
assert r["sonata_backbone_parameters_bitwise_unchanged"]
assert math.isclose(r["raw_fused_aux_loss_weight"], float(sys.argv[2]))
print("optimized_v3_formal_result_verified", r["seed"], r["point_ablation"], r["best_step"])
PY
}

run_job() {
  local name="$1" seed="$2" ablation="$3" aux_weight="$4" gpu="$5"
  local output="${EXPERIMENT_ROOT}/${name}" result="${EXPERIMENT_ROOT}/${name}/result.json"
  local log="${LOG_ROOT}/optimized_v3_formal_${name}.log"
  if [[ -s "${result}" ]]; then verify_result "${result}" "${aux_weight}"; return 0; fi
  if [[ -d "${output}" ]] && find "${output}" -mindepth 1 -print -quit | grep -q .; then
    echo "optimized_v3_formal_nonempty_output_without_result:${output}"
    return 5
  fi
  mkdir -p "${output}"
  (
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PATH="${RUNTIME_ROOT}/conda_env/bin:${PATH}"
    export LD_LIBRARY_PATH="${RUNTIME_ROOT}/conda_env/lib:${LD_LIBRARY_PATH:-}"
    export HF_HOME="${RUNTIME_ROOT}/hf_home"
    export TORCH_HOME="${RUNTIME_ROOT}/torch_home"
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    cd "${PROJECT_ROOT}"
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
      --train-decisions-per-scene "${TRAIN_DECISIONS_PER_SCENE}" \
      --validation-decisions "${VALIDATION_DECISIONS}" \
      --seed "${seed}" \
      --point-ablation "${ablation}" \
      --adapter-lr "${ADAPTER_LR}" \
      --gate-lr "${GATE_LR}" \
      --initial-fusion-scale "${INITIAL_FUSION_SCALE}" \
      --raw-fused-aux-loss-weight "${aux_weight}" \
      --evaluation-fusion-scale "${CALIBRATED_FUSION_SCALE}" \
      --output-dir "${output}" >"${log}" 2>&1
    verify_result "${result}" "${aux_weight}"
  )
}

mapfile -t GPUS < <(wait_for_gpus 4)
"${PYTHON}" - "${RESERVATION}" "$$" "${GPUS[@]}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "launcher_pid": int(sys.argv[2]),
    "gpus": [int(value) for value in sys.argv[3:]],
    "purpose": "optimized_v3_formal_up_to_four_gpu",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY

pids=()
run_job full_seed42 42 full "${RAW_FUSED_AUX_LOSS_WEIGHT}" "${GPUS[0]}" & pids+=("$!")
run_job full_seed123 123 full "${RAW_FUSED_AUX_LOSS_WEIGHT}" "${GPUS[1]}" & pids+=("$!")
run_job full_seed777 777 full "${RAW_FUSED_AUX_LOSS_WEIGHT}" "${GPUS[2]}" & pids+=("$!")
run_job aux_ablation_seed42 42 full "${AUX_ABLATION_WEIGHT}" "${GPUS[3]}" & pids+=("$!")
for pid in "${pids[@]}"; do wait "${pid}"; done

# Re-check rather than assuming the same devices remain available between waves.
mapfile -t GPUS2 < <(wait_for_gpus 2)
pids=()
run_job no_confidence_seed42 42 no_confidence "${RAW_FUSED_AUX_LOSS_WEIGHT}" "${GPUS2[0]}" & pids+=("$!")
run_job shuffled_positions_seed42 42 shuffled_positions "${RAW_FUSED_AUX_LOSS_WEIGHT}" "${GPUS2[1]}" & pids+=("$!")
for pid in "${pids[@]}"; do wait "${pid}"; done

"${PYTHON}" scripts/summarize_ptv3_multiscene_experiments.py \
  --experiment-root "${EXPERIMENT_ROOT}" \
  --output "${SUMMARY}"

"${PYTHON}" - "${SUMMARY}" "${EXPERIMENT_ROOT}" "${SELECTION}" <<'PY'
import json
import math
import statistics
import sys
from pathlib import Path

summary = json.load(open(sys.argv[1]))
root = Path(sys.argv[2])
selection = json.load(open(sys.argv[3]))
scale_key = f"{float(selection['calibrated_fusion_scale']):.8g}"

def calibrated(name):
    result = json.load(open(root / name / "result.json"))
    return result["fusion_scale_sweep"][scale_key]["aggregate"]["fused"]

full = [calibrated(f"full_seed{seed}") for seed in (42, 123, 777)]
baseline = json.load(open(root / "full_seed42" / "result.json"))[
    "best_validation"
]["aggregate"]["baseline"]
metric_names = (
    "mean_loss", "ground_accuracy", "ground_top5_accuracy",
    "decision_accuracy", "joint_accuracy",
)
calibrated_multiseed = {}
for metric in metric_names:
    values = [row[metric] for row in full]
    mean = statistics.mean(values)
    std = statistics.stdev(values)
    half_width = 4.3026527299 * std / math.sqrt(len(values))
    calibrated_multiseed[metric] = {
        "values": values,
        "mean": mean,
        "sample_std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
        "minus_baseline": mean - baseline[metric],
    }

aux_ablation = json.load(open(root / "aux_ablation_seed42" / "result.json"))
summary["optimized_v3_selection"] = selection
summary["calibrated_fusion_scale"] = float(scale_key)
summary["calibrated_full_multiseed"] = calibrated_multiseed
summary["calibrated_seed42_ablations"] = {
    "no_confidence": calibrated("no_confidence_seed42"),
    "shuffled_positions": calibrated("shuffled_positions_seed42"),
    "opposite_raw_aux_weight": aux_ablation["fusion_scale_sweep"][scale_key]["aggregate"]["fused"],
}
summary["raw_aux_weight_ablation_seed42"] = {
    "selected_raw_aux_weight": selection["raw_fused_aux_loss_weight"],
    "ablation_raw_aux_weight": aux_ablation["raw_fused_aux_loss_weight"],
    "best_step": aux_ablation["best_step"],
    "metrics": aux_ablation["best_validation"]["aggregate"]["fused"],
}
summary["closed_loop_navigation_claim_allowed"] = False
summary["sr_spl_claim_allowed"] = False
Path(sys.argv[1]).write_text(json.dumps(summary, indent=2) + "\n")
print("optimized_v3_formal_complete")
PY
