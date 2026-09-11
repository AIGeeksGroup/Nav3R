#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_IDS_TEXT="${CORRECTNAV_FIS_GPU_IDS:-2 3 4 5 6 7}"
read -r -a GPU_IDS <<<"${GPU_IDS_TEXT}"
NUM_SHARDS=6
SHARD_IDS=(0 1 2 3 4 5)
(( ${#GPU_IDS[@]} >= 1 && ${#GPU_IDS[@]} <= 8 )) || {
  echo "CORRECTNAV_FIS_GPU_IDS must name 1-8 physical GPUs" >&2; exit 2;
}
declare -A SEEN_GPU=()
for gpu in "${GPU_IDS[@]}"; do
  [[ "${gpu}" =~ ^[0-7]$ && -z "${SEEN_GPU[${gpu}]:-}" ]] || {
    echo "invalid or repeated physical GPU in CORRECTNAV_FIS_GPU_IDS: ${gpu}" >&2; exit 2;
  }
  SEEN_GPU["${gpu}"]=1
done
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
STATUS="${STATUS_ROOT}/correctnav_fis_cache_pipeline.json"
LOCK="${STATUS_ROOT}/correctnav_fis_cache_pipeline.lock"
LOG="${STATUS_ROOT}/correctnav_fis_cache_pipeline.log"
INDEX_ROOT="${ROOT}/runtime/correctnav/fis_cache/index"
FEATURE_INDEX_ROOT="${ROOT}/runtime/correctnav/fis_cache/features/index"
VALIDATION_ROOT="${ROOT}/runtime/correctnav/fis_cache/validation"

mkdir -p "${STATUS_ROOT}" "${FEATURE_INDEX_ROOT}" "${VALIDATION_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "cache pipeline already running" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${GPU_IDS_TEXT}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1]); old={}
if p.is_file(): old=json.loads(p.read_text())
d={
    "schema":"nav3r-correctnav-fis-cache-pipeline-status/v1",
    "status":sys.argv[2], "stage":sys.argv[3],
    "started_at":old.get("started_at", datetime.now(timezone.utc).isoformat()),
    "updated_at":datetime.now(timezone.utc).isoformat(),
    "gpu_ids":[int(value) for value in sys.argv[4].split()],
    "logical_shards":int(sys.argv[5]), "external_process_interference":False,
}
t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,p)
PY
}
trap 'rc=$?; if (( rc != 0 )); then write_status failed "pipeline stopped at retained stage; no external process was signalled"; fi' EXIT

result_path() {
  local stage="$1" split="$2" shard="$3" suffix="${4:-}"
  printf '%s/correctnav_fis_%s_%s_shard%sof%s%s_result.json\n' \
    "${STATUS_ROOT}" "${stage}" "${split}" "${shard}" "${NUM_SHARDS}" "${suffix}"
}

wait_for_existing_train_rgbd() {
  write_status running "waiting for the already-running six train RGB-D shards"
  while true; do
    local ready=1 shard path
    for shard in "${SHARD_IDS[@]}"; do
      path="$(result_path rgbd train "${shard}")"
      if [[ ! -s "${path}" ]] || ! "${PYTHON}" -c \
        'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
        "${path}"; then
        ready=0
      fi
    done
    (( ready == 1 )) && break
    sleep 60
  done
  # Result JSON is written immediately before each launcher exits.  Give all
  # six owned workers time to release their contexts; the next launchers also
  # enforce their independent two-sample idle gates.
  sleep 60
}

all_wave_gpus_idle_once() {
  local gpu uuid pids metrics util mem
  for gpu in "$@"; do
    uuid="$(nvidia-smi --id="${gpu}" --query-gpu=uuid --format=csv,noheader,nounits)"
    pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}')"
    metrics="$(nvidia-smi --id="${gpu}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
    IFS=',' read -r util mem <<<"${metrics}"
    [[ -z "${pids}" ]] && (( util == 0 && mem < 4096 )) || return 1
  done
}

wait_for_wave_gpus_idle() {
  local stage="$1" split="$2"; shift 2
  local batch_gpus=("$@")
  write_status running "waiting_for_idle_gpus_before_${stage}_${split}"
  while true; do
    if all_wave_gpus_idle_once "${batch_gpus[@]}"; then
      sleep 31
      all_wave_gpus_idle_once "${batch_gpus[@]}" && return
    fi
    sleep 60
  done
}

run_wave() {
  local launcher="$1" split="$2" stage="$3"
  local pool_size="${#GPU_IDS[@]}" start slot shard gpu pid failed=0
  local pids=() batch_gpus=()
  for (( start=0; start<NUM_SHARDS; start+=pool_size )); do
    pids=(); batch_gpus=()
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      batch_gpus+=("${GPU_IDS[${slot}]}")
    done
    wait_for_wave_gpus_idle "${stage}" "${split}" "${batch_gpus[@]}"
    write_status running "${stage}_${split}_logical_shards_${start}_through_$((start+${#batch_gpus[@]}-1))"
    for (( slot=0; slot<${#batch_gpus[@]}; slot++ )); do
      shard=$((start+slot)); gpu="${batch_gpus[${slot}]}"
      (
        export CORRECTNAV_FIS_GPU_ID="${gpu}"
        export CORRECTNAV_FIS_SPLIT="${split}"
        export CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}"
        export CORRECTNAV_FIS_SHARD_INDEX="${shard}"
        unset CORRECTNAV_FIS_MAX_ROUTES
        bash "${ROOT}/scripts/${launcher}"
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "${pid}" || failed=1
    done
    (( failed == 0 )) || return 1
  done
}

validate_stage() {
  local stage="$1" split="$2" expected="$3"
  local paths=() shard
  for shard in "${SHARD_IDS[@]}"; do
    paths+=("$(result_path "${stage}" "${split}" "${shard}")")
  done
  "${PYTHON}" "${ROOT}/scripts/validate_correctnav_fis_cache_stage.py" \
    --stage "${stage}" --split "${split}" \
    --index-jsonl "${INDEX_ROOT}/${split}.jsonl" \
    --result-json "${paths[@]}" --expected-episodes "${expected}" \
    --num-shards "${NUM_SHARDS}" \
    --output "${VALIDATION_ROOT}/${stage}_${split}.json"
}

validation_complete() {
  local stage="$1" split="$2" expected="$3"
  local validation="${VALIDATION_ROOT}/${stage}_${split}.json"
  [[ -s "${validation}" ]] || return 1
  "${PYTHON}" - "${validation}" "${stage}" "${split}" "${expected}" \
    "${NUM_SHARDS}" "${INDEX_ROOT}/${split}.jsonl" <<'PY'
import hashlib,json,sys
from pathlib import Path

validation=Path(sys.argv[1]); stage=sys.argv[2]; split=sys.argv[3]
expected=int(sys.argv[4]); shards=int(sys.argv[5]); index_path=Path(sys.argv[6])
row=json.loads(validation.read_text())
if row.get("status")!="complete" or row.get("stage")!=stage or row.get("split")!=split:
    raise SystemExit(1)
if row.get("episode_count")!=expected:
    raise SystemExit(1)
if stage=="rgbd" and row.get("result_requested_episode_count")!=expected:
    raise SystemExit(1)
if stage in {"depth", "point"} and row.get("route_reference_count")!=expected:
    raise SystemExit(1)
if stage in {"depth", "point"} and (
    int(row.get("shared_route_count", 0)) <= 0
    or row.get("shared_route_count") != row.get("result_route_count")
):
    raise SystemExit(1)
if stage=="depth" and row.get("depth_contract") != {
    "checkpoint_sha256":"f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a",
    "encoder_input_size":256,
    "tokens_per_frame":16,
    "token_dim":128,
    "encoder_frozen_bitwise_unchanged":True,
}:
    raise SystemExit(1)
if stage=="point" and row.get("point_contract") != {
    "zplusm_weights_sha256":"68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1",
    "sonata_checkpoint_sha256":"c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50",
    "tokens_per_snapshot":64,
    "token_dim":1088,
    "slow_interval":4,
    "max_window_frames":8,
    "minimum_required_trusted_voxels":128,
    "insufficient_snapshot_policy":"skip refresh and retain the latest earlier causal point memory; never lower the trusted-voxel threshold",
    "all_invalid_route_policy":"retain full episode with point tokens masked; never lower geometric validity thresholds",
    "future_frame_leakage":False,
    "sonata_frozen_bitwise_unchanged":True,
}:
    raise SystemExit(1)
if stage=="point" and int(row.get("snapshot_count", 0))<=0:
    raise SystemExit(1)
if row.get("future_frame_leakage") is not False:
    raise SystemExit(1)
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()
if row.get("index_sha256")!=sha(index_path):
    raise SystemExit(1)
results=row.get("result_json", [])
if len(results)!=shards:
    raise SystemExit(1)
for result in results:
    path=Path(result["path"])
    if not path.is_file() or result.get("sha256")!=sha(path):
        raise SystemExit(1)
PY
}

result_set_complete() {
  local stage="$1" split="$2" shard path
  for shard in "${SHARD_IDS[@]}"; do
    path="$(result_path "${stage}" "${split}" "${shard}")"
    [[ -s "${path}" ]] || return 1
    "${PYTHON}" - "${path}" "${stage}" "${split}" "${shard}" "${NUM_SHARDS}" <<'PY' || return 1
import json,sys
row=json.load(open(sys.argv[1])); stage=sys.argv[2]; split=sys.argv[3]
shard=int(sys.argv[4]); shards=int(sys.argv[5])
valid=(
    row.get("status")=="complete"
    and row.get("split")==split
    and int(row.get("shard_index",-1))==shard
    and int(row.get("num_shards",-1))==shards
)
if stage=="point":
    valid=valid and int(row.get("failed_routes",-1))==0 and row.get("sonata_bitwise_unchanged") is True
elif stage=="depth":
    valid=valid and row.get("frozen_bitwise_unchanged") is True
raise SystemExit(0 if valid else 1)
PY
  done
}

ensure_stage() {
  local launcher="$1" stage="$2" split="$3" expected="$4"
  if validation_complete "${stage}" "${split}" "${expected}"; then
    write_status running "reusing_strictly_validated_${stage}_${split}"
    return
  fi
  if result_set_complete "${stage}" "${split}"; then
    write_status running "strictly_validating_existing_complete_${stage}_${split}_result_set"
  else
    run_wave "${launcher}" "${split}" "${stage}"
  fi
  validate_stage "${stage}" "${split}" "${expected}"
}

point_smoke_complete() {
  local status="${STATUS_ROOT}/correctnav_fis_point_train_shard0of${NUM_SHARDS}_smoke1.json"
  local result="${STATUS_ROOT}/correctnav_fis_point_train_shard0of${NUM_SHARDS}_smoke1_result.json"
  [[ -s "${status}" && -s "${result}" ]] || return 1
  "${PYTHON}" - "${status}" "${result}" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2]))
valid=(
    s.get("status")=="complete"
    and r.get("status")=="complete"
    and r.get("split")=="train"
    and int(r.get("route_count", 0))==1
    and int(r.get("materialized_routes", 0))+int(r.get("already_complete_routes", 0))==1
    and int(r.get("failed_routes", -1))==0
    and int(r.get("snapshot_count", 0))>0
    and r.get("sonata_bitwise_unchanged") is True
    and r.get("sonata_parameter_sha256_before")==r.get("sonata_parameter_sha256_after")
)
raise SystemExit(0 if valid else 1)
PY
}

if validation_complete rgbd train 10819; then
  write_status running "reusing_strictly_validated_rgbd_train"
else
  wait_for_existing_train_rgbd
  validate_stage rgbd train 10819
fi

ensure_stage run_correctnav_fis_rgbd_materialization_h800.sh rgbd val_seen 778

ensure_stage run_correctnav_fis_depth_materialization_h800.sh depth train 10819
ensure_stage run_correctnav_fis_depth_materialization_h800.sh depth val_seen 778

if validation_complete point train 10819; then
  write_status running "reusing_strictly_validated_point_train"
elif point_smoke_complete; then
  write_status running "reusing_completed_point_train_real_gpu_smoke"
else
  write_status running "point_train_real_gpu_smoke"
  (
    export CORRECTNAV_FIS_GPU_ID="${GPU_IDS[0]}" CORRECTNAV_FIS_SPLIT=train
    export CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}" CORRECTNAV_FIS_SHARD_INDEX=0
    export CORRECTNAV_FIS_MAX_ROUTES=1
    bash "${ROOT}/scripts/run_correctnav_fis_point_materialization_h800.sh"
  )
fi

ensure_stage run_correctnav_fis_point_materialization_h800.sh point train 10819
ensure_stage run_correctnav_fis_point_materialization_h800.sh point val_seen 778

write_status running "building_split_safe_training_indices"
for split in train val_seen; do
  "${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_training_samples.py" \
    --index-jsonl "${INDEX_ROOT}/${split}.jsonl" --split "${split}" \
    --output-jsonl "${FEATURE_INDEX_ROOT}/${split}.jsonl" \
    --manifest-json "${FEATURE_INDEX_ROOT}/${split}_manifest.json" \
    --history-frames 8 --prediction-horizon 4 --max-steps 162
done
"${PYTHON}" - "${FEATURE_INDEX_ROOT}/train_manifest.json" "${FEATURE_INDEX_ROOT}/val_seen_manifest.json" <<'PY'
import json,sys
expected={"train":10819,"val_seen":778}
for path in sys.argv[1:]:
    row=json.load(open(path)); split=row["split"]
    expected_goal={"visibility_proxy_classes":2,"relative_direction_bins":8,"distance_bins":5,"distance_edges_m":[1.0,3.0,5.0,10.0],"goal_coordinates_exposed_as_model_input":False}
    if row.get("status")!="complete" or row.get("future_frame_leakage") is not False:
        raise RuntimeError(f"invalid training index manifest: {path}")
    if row.get("episode_count")!=expected[split]:
        raise RuntimeError(f"episode count mismatch: {path}")
    if row.get("sample_count")!=row.get("unique_sample_identity_count"):
        raise RuntimeError(f"sample identity mismatch: {path}")
    if row.get("goal_auxiliary_supervision")!=expected_goal:
        raise RuntimeError(f"goal auxiliary supervision contract mismatch: {path}")
PY

write_status complete "train+val_seen RGB-D/depth/causal-point caches and training indices complete"
trap - EXIT
