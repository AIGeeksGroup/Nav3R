#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
FROZEN_CONFIG="${CORRECTNAV_FIS_FROZEN_CONFIG:?set CORRECTNAV_FIS_FROZEN_CONFIG}"
EXPERIMENT_STATUS="${ROOT}/runtime/correctnav/status/formal_20260811/correctnav_fis_experiment_pipeline.json"
GPU_IDS_TEXT="${CORRECTNAV_FIS_GPU_IDS:-2 3 4 5 6 7}"
[[ -s "${EXPERIMENT_STATUS}" ]] || {
  echo "formal panel requires the experiment controller status and its recorded GPU pool" >&2
  exit 2
}
RECORDED_GPU_IDS_TEXT="$(${PYTHON} -c \
  'import json,sys; print(" ".join(str(v) for v in json.load(open(sys.argv[1])).get("gpu_ids", [])))' \
  "${EXPERIMENT_STATUS}")"
[[ -n "${RECORDED_GPU_IDS_TEXT}" ]] || {
  echo "experiment controller status has no recorded GPU pool" >&2
  exit 2
}
if [[ "${GPU_IDS_TEXT}" != "${RECORDED_GPU_IDS_TEXT}" ]]; then
  echo "formal panel overriding mismatched GPU request with the experiment controller's recorded physical pool" >&2
  fi
GPU_IDS_TEXT="${RECORDED_GPU_IDS_TEXT}"
export CORRECTNAV_FIS_GPU_IDS="${GPU_IDS_TEXT}"
read -r -a GPU_IDS <<<"${GPU_IDS_TEXT}"
NUM_SHARDS=6
EXPECTED_EPISODES=1839

(( ${#GPU_IDS[@]} >= 1 && ${#GPU_IDS[@]} <= 8 )) || {
  echo "formal panel requires 1-8 distinct GPU IDs" >&2
  exit 2
}
declare -A seen_gpu=()
for gpu in "${GPU_IDS[@]}"; do
  (( gpu >= 0 && gpu <= 7 )) || { echo "invalid physical GPU ${gpu}" >&2; exit 2; }
  [[ -z "${seen_gpu[${gpu}]:-}" ]] || { echo "duplicate physical GPU ${gpu}" >&2; exit 2; }
  seen_gpu[${gpu}]=1
done

FROZEN_SHA="$(${PYTHON} -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "${FROZEN_CONFIG}")"
read -r PREPARATION_MANIFEST ASSET_PREFREEZE ASSET_PREFREEZE_SHA < <(
  "${PYTHON}" -c \
    'import json,sys; f=json.load(open(sys.argv[1])); print(f["preparation_manifest"]["path"],f["asset_audit"]["path"],f["asset_audit"]["sha256"])' \
    "${FROZEN_CONFIG}"
)
read -r FROZEN_EVALUATION_SEED FROZEN_SLOW FROZEN_CONFIDENCE FROZEN_AGE FROZEN_MARGIN < <(
  "${PYTHON}" -c \
    'import json,sys; s=json.load(open(sys.argv[1]))["settings"]; print(s["evaluation_seed"],s["slow_interval"],s["confidence_threshold"],s["max_point_age"],s["safety_margin_m"])' \
    "${FROZEN_CONFIG}"
)
PANEL_ID="correctnav_fis_val_unseen_${FROZEN_SHA:0:16}"
PANEL_ROOT="${ROOT}/runtime/correctnav/formal_20260811/${PANEL_ID}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811/formal_panel"
STATUS="${STATUS_ROOT}/${PANEL_ID}.json"
LOCK="${STATUS_ROOT}/${PANEL_ID}.lock"
LOG="${STATUS_ROOT}/${PANEL_ID}.log"
SUMMARY_JSON="${PANEL_ROOT}/formal_summary.json"
SUMMARY_CSV="${PANEL_ROOT}/formal_metrics.csv"
ASSET_PREFLIGHT="${PANEL_ROOT}/formal_asset_preflight.json"
REPORT_MD="${PANEL_ROOT}/formal_report.md"
DELIVERY_MANIFEST="${PANEL_ROOT}/lightweight_delivery_manifest.json"

mkdir -p "${STATUS_ROOT}" "${PANEL_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "formal panel already running: ${PANEL_ID}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${PANEL_ID}" "${FROZEN_CONFIG}" "${FROZEN_SHA}" "${GPU_IDS_TEXT}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1]); previous={}
if p.is_file():
    previous=json.loads(p.read_text())
d={
    "schema":"nav3r-correctnav-fis-formal-panel-status/v1",
    "status":sys.argv[2], "message":sys.argv[3], "panel_id":sys.argv[4],
    "split":"val_unseen", "selection_split":"val_seen",
    "frozen_config":str(Path(sys.argv[5]).resolve()),
    "frozen_config_sha256":sys.argv[6],
    "started_at":previous.get("started_at", datetime.now(timezone.utc).isoformat()),
    "updated_at":datetime.now(timezone.utc).isoformat(),
    "one_shot_no_seed_or_group_reruns":True,
    "gpu_ids":[int(value) for value in sys.argv[7].split()],
    "gpu_pool_source":"experiment_controller_recorded_gpu_ids",
    "gpu_pool_matches_experiment_controller":True,
    "logical_shards":int(sys.argv[8]),
}

t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,p)
PY
}

panel_gpus_idle_once() {
  local gpu uuid pids metrics util mem
  for gpu in "$@"; do
    uuid="$(nvidia-smi --id="${gpu}" --query-gpu=uuid --format=csv,noheader,nounits)"
    pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}')"
    metrics="$(nvidia-smi --id="${gpu}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
    IFS=',' read -r util mem <<<"${metrics}"
    [[ -z "${pids}" ]] && (( util == 0 && mem < 4096 )) || return 1
  done
}

wait_for_panel_gpus_idle() {
  local stage="$1"; shift
  local requested_gpus=("$@")
  write_status running "waiting_for_idle_gpus_before_${stage}"
  while true; do
    if panel_gpus_idle_once "${requested_gpus[@]}"; then
      sleep 31
      panel_gpus_idle_once "${requested_gpus[@]}" && return
    fi
    sleep 60
  done
}

if [[ -f "${STATUS}" ]]; then
  existing_sha="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1])).get("frozen_config_sha256",""))' "${STATUS}")"
  existing_status="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "${STATUS}")"
  [[ "${existing_sha}" == "${FROZEN_SHA}" ]] || {
    echo "formal root belongs to a different frozen configuration" >&2; exit 2;
  }
  [[ "${existing_status}" != "complete" ]] || {
    echo "formal panel already complete; rerun is forbidden" >&2; exit 5;
  }
fi

trap 'rc=$?; if (( rc != 0 )); then write_status failed "formal panel stopped; retained outputs may only be resumed, never cherry-picked"; fi' EXIT
write_status running "recomputing immutable assets before any val_unseen process starts"
"${PYTHON}" "${ROOT}/scripts/verify_correctnav_fis_formal_assets.py" \
  --project-root "${ROOT}" \
  --preparation-manifest "${PREPARATION_MANIFEST}" \
  --expected-audit "${ASSET_PREFREEZE}" \
  --expected-audit-sha256 "${ASSET_PREFREEZE_SHA}" \
  --output "${ASSET_PREFLIGHT}" >/dev/null
write_status running "asset preflight exactly matched; starting or resume-continuing the single frozen val_unseen panel"

checkpoint_path() {
  "${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]][sys.argv[3]]["path"])' \
    "${FROZEN_CONFIG}" "$1" "$2"
}

run_wave() {
  local group="$1" mode="$2" seed="$3" lora="$4" adapter="$5"
  local trial="${PANEL_ID}_${group}_seed${seed}"
  local pool_size="${#GPU_IDS[@]}" start slot shard gpu pid failed=0
  local pids=() batch_gpus=()
  echo "formal wave ${group} seed=${seed} mode=${mode} shards=${NUM_SHARDS}"
  for (( start=0; start<NUM_SHARDS; start+=pool_size )); do
    pids=(); batch_gpus=()
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      batch_gpus+=("${GPU_IDS[${slot}]}")
    done
    wait_for_panel_gpus_idle "${group}_seed${seed}_shards_${start}" "${batch_gpus[@]}"
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      shard=$((start+slot)); gpu="${GPU_IDS[${slot}]}"
      (
        export CORRECTNAV_FIS_GPU_ID="${gpu}"
        export CORRECTNAV_FIS_SPLIT=val_unseen
        export CORRECTNAV_FIS_POLICY_MODE="${mode}"
        export CORRECTNAV_FIS_GROUP_LABEL="${group}"
        export CORRECTNAV_FIS_SEED="${seed}"
        export CORRECTNAV_FIS_EVALUATION_SEED="${FROZEN_EVALUATION_SEED}"
        export CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}"
        export CORRECTNAV_FIS_SHARD_INDEX="${shard}"
        export CORRECTNAV_FIS_FORMAL=1
        export CORRECTNAV_FIS_MAX_EPISODES=0
        export CORRECTNAV_FIS_SAVE_VIDEO=1
        export CORRECTNAV_FIS_FROZEN_CONFIG="${FROZEN_CONFIG}"
        export CORRECTNAV_FIS_EVAL_TRIAL="${trial}"
        export CORRECTNAV_FIS_LORA_PATH="${lora}"
        export CORRECTNAV_FIS_ADAPTER_PATH="${adapter}"
        export CORRECTNAV_FIS_SLOW_INTERVAL="${FROZEN_SLOW}"
        export CORRECTNAV_FIS_CONFIDENCE_THRESHOLD="${FROZEN_CONFIDENCE}"
        export CORRECTNAV_FIS_MAX_POINT_AGE="${FROZEN_AGE}"
        export CORRECTNAV_FIS_SAFETY_MARGIN="${FROZEN_MARGIN}"
        bash "${ROOT}/scripts/run_correctnav_fis_eval_h800.sh"
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "${pid}" || failed=1
    done
    (( failed == 0 )) || return 1
  done
}

run_wave G0 single1 42 "" ""
run_wave G1 single1_zplusm 42 "" ""
for seed in 42 123 777; do
  lora="$(checkpoint_path "${seed}" lora)"
  adapter="$(checkpoint_path "${seed}" fis_adapter)"
  run_wave G2 fis_single1 "${seed}" "${lora}" "${adapter}"
  run_wave G3 fis_single1_zplusm "${seed}" "${lora}" "${adapter}"
done

g0_root="${ROOT}/runtime/correctnav/formal_20260811/${PANEL_ID}_G0_seed42/jsonl"
g1_root="${ROOT}/runtime/correctnav/formal_20260811/${PANEL_ID}_G1_seed42/jsonl"
summary_args=(
  --g0 "${g0_root}"/*.jsonl
  --g1 "${g1_root}"/*.jsonl
)
for seed in 42 123 777; do
  g2_root="${ROOT}/runtime/correctnav/formal_20260811/${PANEL_ID}_G2_seed${seed}/jsonl"
  g3_root="${ROOT}/runtime/correctnav/formal_20260811/${PANEL_ID}_G3_seed${seed}/jsonl"
  summary_args+=("--seed${seed}-g2" "${g2_root}"/*.jsonl)
  summary_args+=("--seed${seed}-g3" "${g3_root}"/*.jsonl)
done
"${PYTHON}" "${ROOT}/scripts/summarize_correctnav_fis_multiseed.py" \
  "${summary_args[@]}" \
  --expected-episodes "${EXPECTED_EPISODES}" \
  --require-video --frozen-config "${FROZEN_CONFIG}" \
  --output-json "${SUMMARY_JSON}" --output-csv "${SUMMARY_CSV}"

decision="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "${SUMMARY_JSON}")"
"${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_formal_report.py" \
  --summary-json "${SUMMARY_JSON}" --metrics-csv "${SUMMARY_CSV}" \
  --frozen-config "${FROZEN_CONFIG}" \
  --asset-audit "${ASSET_PREFREEZE}" --asset-preflight "${ASSET_PREFLIGHT}" \
  --official4-val-seen-summary "${ROOT}/runtime/correctnav/fis_evaluation/val_seen_rgb_official4_seed42/group_summary.json" \
  --g0-val-seen-summary "${ROOT}/runtime/correctnav/fis_evaluation/val_seen_G0_seed42/group_summary.json" \
  --output-markdown "${REPORT_MD}" --output-manifest "${DELIVERY_MANIFEST}" >/dev/null
write_status complete "single frozen val_unseen panel complete; decision=${decision}; no rerun or retuning permitted"
trap - EXIT
