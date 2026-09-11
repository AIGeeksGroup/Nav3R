#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_IDS_TEXT="${CORRECTNAV_FIS_GPU_IDS:-2 3 4 5 6 7}"
read -r -a GPU_IDS <<<"${GPU_IDS_TEXT}"
SEEDS=(42 123 777)
NUM_SHARDS=6
SHARD_IDS=(0 1 2 3 4 5)
(( ${#GPU_IDS[@]} >= ${#SEEDS[@]} && ${#GPU_IDS[@]} <= 8 )) || {
  echo "experiment pipeline requires 3-8 physical GPUs" >&2; exit 2;
}
declare -A SEEN_GPU=()
for gpu in "${GPU_IDS[@]}"; do
  [[ "${gpu}" =~ ^[0-7]$ && -z "${SEEN_GPU[${gpu}]:-}" ]] || {
    echo "invalid or repeated physical GPU: ${gpu}" >&2; exit 2;
  }
  SEEN_GPU["${gpu}"]=1
done
PLAN="${ROOT}/configs/correctnav_fis_val_seen_candidates.json"
CACHE_STATUS="${ROOT}/runtime/correctnav/status/formal_20260811/correctnav_fis_cache_pipeline.json"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
STATUS="${STATUS_ROOT}/correctnav_fis_experiment_pipeline.json"
# CephFS can retain a distributed flock after an ungraceful controller SIGTERM.
# The systemd controller is host-local, so keep its mutual-exclusion lock on the
# local runtime filesystem while retaining the historical CephFS lock as evidence.
RUNTIME_LOCK_ROOT="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nav3r-correctnav-fis"
LOCK="${RUNTIME_LOCK_ROOT}/correctnav_fis_experiment_pipeline.lock"
LOG="${STATUS_ROOT}/correctnav_fis_experiment_pipeline.log"
EVAL_ROOT="${ROOT}/runtime/correctnav/fis_evaluation"
TRIAL_ROOT="${ROOT}/runtime/correctnav/fis_trials"
SELECTION_ROOT="${ROOT}/runtime/correctnav/val_seen_selection"
FLYWHEEL_ROOT="${ROOT}/runtime/correctnav/fis_flywheel"
FEATURE_INDEX_ROOT="${ROOT}/runtime/correctnav/fis_cache/features/index"
PREPARATION_MANIFEST="${ROOT}/runtime/correctnav/status/correctnav_fis_preparation_manifest.json"
ASSET_AUDIT="${STATUS_ROOT}/asset_audit_before_freeze.json"
FINAL_REMOTE_TEST_LOG="${STATUS_ROOT}/correctnav_fis_final_remote_tests.log"
FINAL_REMOTE_TEST_JSON="${STATUS_ROOT}/correctnav_fis_final_remote_tests.json"
FASTDTW_PACKAGE_ROOT="${ROOT}/runtime/correctnav/dependencies/python/fastdtw-0.3.4"
FASTDTW_SOURCE_ARCHIVE="${ROOT}/runtime/correctnav/dependencies/sources/fastdtw-0.3.4.tar.gz"
FASTDTW_AUDIT="${STATUS_ROOT}/correctnav_fis_fastdtw_compat_audit.json"
read -r WARMUP_STEPS LORA_STEPS FLYWHEEL_STEPS TRAIN_EVAL_EVERY < <(
  "${PYTHON}" -c \
    'import json,sys; h=json.load(open(sys.argv[1]))["training_horizons"]; print(h["projector_warmup_optimizer_steps"],h["lora_sft_optimizer_steps"],h["flywheel_sft_optimizer_steps"],h["checkpoint_eval_every_optimizer_steps"])' \
    "${PLAN}"
)
[[ "${WARMUP_STEPS}" == 2048 && "${LORA_STEPS}" == 4096 && \
   "${FLYWHEEL_STEPS}" == 2048 && "${TRAIN_EVAL_EVERY}" == 512 ]] || {
  echo "unexpected preregistered training horizons" >&2; exit 2;
}

mkdir -p "${STATUS_ROOT}" "${SELECTION_ROOT}" "${RUNTIME_LOCK_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "experiment pipeline already running" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${GPU_IDS_TEXT}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1]); old={}
if p.is_file(): old=json.loads(p.read_text())
d={
    "schema":"nav3r-correctnav-fis-experiment-pipeline-status/v1",
    "status":sys.argv[2], "stage":sys.argv[3],
    "started_at":old.get("started_at", datetime.now(timezone.utc).isoformat()),
    "updated_at":datetime.now(timezone.utc).isoformat(),
    "gradient_split":"train", "selection_split":"val_seen",
    "formal_split":"val_unseen", "val_unseen_retuning_forbidden":True,
    "seeds":[42,123,777],
    "gpu_ids":[int(value) for value in sys.argv[4].split()],
    "logical_shards":int(sys.argv[5]),
    "external_process_interference":False,
}

t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,p)
PY
}

controller_gpus_idle_once() {
  local gpu uuid pids metrics util mem
  for gpu in "$@"; do
    uuid="$(nvidia-smi --id="${gpu}" --query-gpu=uuid --format=csv,noheader,nounits)"
    pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}')"
    metrics="$(nvidia-smi --id="${gpu}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
    IFS=',' read -r util mem <<<"${metrics}"
    [[ -z "${pids}" ]] && (( util == 0 && mem < 4096 )) || return 1
  done
}

wait_for_controller_gpus_idle() {
  local stage="$1"; shift
  local requested_gpus=("$@")
  write_status running "waiting_for_idle_gpus_before_${stage}"
  while true; do
    if controller_gpus_idle_once "${requested_gpus[@]}"; then
      sleep 31
      controller_gpus_idle_once "${requested_gpus[@]}" && return
    fi
    sleep 60
  done
}
trap 'rc=$?; if (( rc != 0 )); then write_status failed "pipeline stopped at retained evidence; no GPU process was signalled"; fi' EXIT

wait_for_cache_pipeline() {
  write_status running "waiting_for_complete_multimodal_cache"
  while true; do
    if [[ -s "${CACHE_STATUS}" ]]; then
      cache_state="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "${CACHE_STATUS}")"
      [[ "${cache_state}" != "failed" ]] || {
        echo "cache pipeline failed; training is forbidden" >&2; return 1;
      }
      [[ "${cache_state}" != "complete" ]] || break
    fi
    sleep 60
  done
}

run_final_remote_cpu_tests() {
  write_status running "final_remote_cpu_only_regression_tests"
  "${PYTHON}" -m pytest -q \
    "${ROOT}/tests" \
    "${ROOT}/nav3r/tests/test_correctnav_bridge.py" \
    "${ROOT}/nav3r/tests/test_r2r_closed_loop.py" \
    | tee "${FINAL_REMOTE_TEST_LOG}"
  "${PYTHON}" - "${ROOT}" "${FINAL_REMOTE_TEST_LOG}" "${FINAL_REMOTE_TEST_JSON}" <<'PY'
import hashlib,json,os,re,sys
from datetime import datetime,timezone
from pathlib import Path
root=Path(sys.argv[1]); log=Path(sys.argv[2]); output=Path(sys.argv[3])
text=log.read_text(encoding="utf-8",errors="replace")
matches=re.findall(r"(\d+) passed",text)
if not matches or int(matches[-1]) < 75:
    raise RuntimeError("final remote regression suite did not report at least 75 passing tests")
digest=hashlib.sha256(log.read_bytes()).hexdigest()
targets=[
    root/"tests",
    root/"nav3r/tests/test_correctnav_bridge.py",
    root/"nav3r/tests/test_r2r_closed_loop.py",
]
payload={
    "schema":"nav3r-correctnav-fis-final-remote-tests/v1",
    "status":"complete", "passed":int(matches[-1]), "failed":0,
    "gpu_used":False, "log":str(log.resolve()), "log_sha256":digest,
    "test_root":str((root/"tests").resolve()),
    "test_targets":[str(path.resolve()) for path in targets],
    "created_at":datetime.now(timezone.utc).isoformat(),
}
output.parent.mkdir(parents=True,exist_ok=True)
temporary=output.with_suffix(output.suffix+".tmp")
temporary.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
os.replace(temporary,output)
PY
}

run_fastdtw_compat_audit() {
  write_status running "fastdtw_0_3_4_radius1_compatibility_audit"
  "${PYTHON}" "${ROOT}/scripts/audit_correctnav_fis_fastdtw_compat.py" \
    --package-root "${FASTDTW_PACKAGE_ROOT}" \
    --source-archive "${FASTDTW_SOURCE_ARCHIVE}" \
    --output "${FASTDTW_AUDIT}"
}

trial_result_complete() {
  local trial="$1"
  [[ -s "${TRIAL_ROOT}/${trial}/result.json" ]] && "${PYTHON}" -c \
    'import json,sys; r=json.load(open(sys.argv[1])); raise SystemExit(0 if r.get("status")=="complete" else 1)' \
    "${TRIAL_ROOT}/${trial}/result.json"
}

validate_training_trial() {
  local trial="$1" stage="$2" seed="$3" slow="$4" expected_steps="${5:-0}"
  "${PYTHON}" - "${TRIAL_ROOT}/${trial}" "${stage}" "${seed}" "${slow}" "${expected_steps}" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); stage=sys.argv[2]; seed=int(sys.argv[3]); slow=int(sys.argv[4]); expected_steps=int(sys.argv[5])
r=json.load(open(root/"result.json"))
if r.get("status")!="complete" or r.get("stage")!=stage or r.get("seed")!=seed:
    raise RuntimeError(f"training result mismatch: {root}")
if r.get("selection_split")!="val_seen" or r.get("val_unseen_loaded") is not False:
    raise RuntimeError(f"training split audit failed: {root}")
if r.get("gradient_audit",{}).get("status")!="passed":
    raise RuntimeError(f"training gradient audit failed: {root}")
gradient=r["gradient_audit"]
scope=r.get("stage_trainability",{})
required=set(gradient.get("required_groups",[]))
common_required={"rgb_projector","depth_projector","point_projector","language_rgb_alignment_projector","slow_memory_bridge","previous_memory_gate","goal_auxiliary_heads","memory_boundary"}
if not common_required.issubset(required):
    raise RuntimeError(f"training gradient groups are incomplete: {root}")
forbidden=set(gradient.get("forbidden_groups",[]))
lineage=r.get("initialization_lineage")
if not isinstance(lineage,dict):
    raise RuntimeError(f"training initialization lineage is missing: {root}")
if stage=="projector_warmup":
    if ("fast_action_head" in required or forbidden!={"fast_action_head","lora"}
            or scope.get("projector_warmup_action_head_frozen") is not True
            or not any(name.startswith("fast_action_head.") for name in scope.get("adapter_frozen_parameters",[]))):
        raise RuntimeError(f"projector warmup scope audit failed: {root}")
    if lineage!={"parent_stage":None,"artifacts":{}}:
        raise RuntimeError(f"projector warmup lineage audit failed: {root}")
elif not {"lora","fast_action_head"}.issubset(required):
    raise RuntimeError(f"SFT gradient scope audit failed: {root}")
elif lineage.get("parent_stage") not in ({"lora_sft"} if stage=="flywheel_sft" else {"projector_warmup"}):
    raise RuntimeError(f"SFT parent-stage lineage audit failed: {root}")
if r.get("training_slow_interval")!=slow or r.get("recurrent_slow_memory_training") is not True:
    raise RuntimeError(f"recurrent slow-memory training audit failed: {root}")
if (int(r.get("val_seen_samples",0)) < 38154
        or int(r.get("checkpoint_val_seen_episode_count",0)) != 778
        or int(r.get("checkpoint_val_seen_samples",0)) != 778):
    raise RuntimeError(f"checkpoint val_seen sampling audit failed: {root}")
horizon=r.get("training_horizon",{})
if (int(horizon.get("max_optimizer_steps",-1))!=expected_steps
        or (expected_steps>0 and int(r.get("global_steps",-1))!=expected_steps)):
    raise RuntimeError(f"training horizon audit failed: {root}")
if r.get("answer_target_tokens_used_by_slow_or_fast_policy") is not False:
    raise RuntimeError(f"teacher-forced action tokens leaked into slow/fast policy: {root}")
frozen=r.get("frozen_parameter_audit",{})
if (frozen.get("status")!="passed" or frozen.get("bitwise_unchanged") is not True
        or frozen.get("before")!=frozen.get("after")):
    raise RuntimeError(f"frozen parameter fingerprint audit failed: {root}")
alignment=r.get("best_projector_alignment_audit",{})
if not isinstance(alignment,dict) or int(alignment.get("sample_count",0))<128:
    raise RuntimeError(f"projector alignment audit is missing: {root}")
if stage=="projector_warmup" and alignment.get("status")!="passed":
    raise RuntimeError(f"projector warmup alignment gate failed: {root}")
best=root/"best"
for name in ("fis_adapter.pt","rgb_projector.pt"):
    if not (best/name).is_file() or (best/name).stat().st_size<=0:
        raise RuntimeError(f"missing checkpoint {best/name}")
if stage in {"lora_sft","flywheel_sft"} and not any((best/"lora").rglob("*")):
    raise RuntimeError(f"missing LoRA checkpoint: {best/'lora'}")
PY
}

run_training() {
  local trial="$1" stage="$2" seed="$3" gpu="$4" train_index="$5"
  local initial_adapter="${6:-}" initial_rgb="${7:-}" initial_lora="${8:-}"
  local training_slow="${9:-4}" max_optimizer_steps="${10:-0}"
  if trial_result_complete "${trial}"; then
    validate_training_trial "${trial}" "${stage}" "${seed}" "${training_slow}" "${max_optimizer_steps}"
    return
  fi
  [[ ! -e "${TRIAL_ROOT}/${trial}" ]] || {
    echo "incomplete training output cannot be silently overwritten: ${trial}" >&2; return 1;
  }
  (
    export CORRECTNAV_FIS_GPU_ID="${gpu}" CORRECTNAV_FIS_SEED="${seed}"
    export CORRECTNAV_FIS_STAGE="${stage}" CORRECTNAV_FIS_TRIAL="${trial}"
    export CORRECTNAV_FIS_TRAIN_INDEX="${train_index}"
    export CORRECTNAV_FIS_EVAL_EVERY="${TRAIN_EVAL_EVERY}"
    export CORRECTNAV_FIS_TRAINING_SLOW_INTERVAL="${training_slow}"
    export CORRECTNAV_FIS_MAX_OPTIMIZER_STEPS="${max_optimizer_steps}"
    unset CORRECTNAV_FIS_INITIAL_ADAPTER CORRECTNAV_FIS_INITIAL_RGB_PROJECTOR CORRECTNAV_FIS_INITIAL_LORA
    [[ -z "${initial_adapter}" ]] || export CORRECTNAV_FIS_INITIAL_ADAPTER="${initial_adapter}"
    [[ -z "${initial_rgb}" ]] || export CORRECTNAV_FIS_INITIAL_RGB_PROJECTOR="${initial_rgb}"
    [[ -z "${initial_lora}" ]] || export CORRECTNAV_FIS_INITIAL_LORA="${initial_lora}"
    bash "${ROOT}/scripts/run_correctnav_fis_lora_seed_h800.sh"
  )
  validate_training_trial "${trial}" "${stage}" "${seed}" "${training_slow}" "${max_optimizer_steps}"
}

eval_summary_complete() {
  local trial="$1"
  [[ -s "${EVAL_ROOT}/${trial}/group_summary.json" ]] && "${PYTHON}" -c \
    'import hashlib,json,sys; from pathlib import Path; s=json.load(open(sys.argv[1])); a=s.get("evaluation_attestation",{}); p=a.get("payload",{}); sources=p.get("source_sha256",{}); root=Path(sys.argv[2]); current={"evaluator":"scripts/eval_correctnav_r2r_single_gpu.py","closed_loop":"nav3r/navigation/r2r_closed_loop.py","correctnav_policy":"nav3r/navigation/correctnav_policy.py","fis_policy":"nav3r/navigation/correctnav_fis_policy.py","correctnav_bridge":"nav3r/integration/correctnav_bridge.py","correctnav_official_evaluator":"third_party/CorrectNav/eval_vln_r2r_6.py"}; valid=s.get("status")=="complete" and a.get("sha256"); valid=valid and all(sources.get(k)==hashlib.sha256((root/v).read_bytes()).hexdigest() for k,v in current.items()); raise SystemExit(0 if valid else 1)' \
    "${EVAL_ROOT}/${trial}/group_summary.json" "${ROOT}"
}

run_eval_wave() {
  local mode="$1" group="$2" seed="$3" trial="$4"
  local lora="$5" adapter="$6" slow="$7" confidence="$8" age="$9" margin="${10}"
  local fis_ablation="${11:-full}"
  if eval_summary_complete "${trial}"; then return; fi
  local pool_size="${#GPU_IDS[@]}" start slot shard gpu pid failed=0
  local pids=() batch_gpus=()
  write_status running "val_seen_${trial}"
  for (( start=0; start<NUM_SHARDS; start+=pool_size )); do
    pids=(); batch_gpus=()
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      batch_gpus+=("${GPU_IDS[${slot}]}")
    done
    wait_for_controller_gpus_idle "val_seen_${trial}_shards_${start}" "${batch_gpus[@]}"
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      shard=$((start+slot)); gpu="${GPU_IDS[${slot}]}"
      (
        export CORRECTNAV_FIS_GPU_ID="${gpu}" CORRECTNAV_FIS_SPLIT=val_seen
        export CORRECTNAV_FIS_POLICY_MODE="${mode}" CORRECTNAV_FIS_GROUP_LABEL="${group}"
        export CORRECTNAV_FIS_SEED="${seed}" CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}"
        export CORRECTNAV_FIS_SHARD_INDEX="${shard}" CORRECTNAV_FIS_FORMAL=0
        export CORRECTNAV_FIS_MAX_EPISODES=0 CORRECTNAV_FIS_SAVE_VIDEO=0
        export CORRECTNAV_FIS_EVAL_TRIAL="${trial}"
        export CORRECTNAV_FIS_SLOW_INTERVAL="${slow}"
        export CORRECTNAV_FIS_CONFIDENCE_THRESHOLD="${confidence}"
        export CORRECTNAV_FIS_MAX_POINT_AGE="${age}"
        export CORRECTNAV_FIS_SAFETY_MARGIN="${margin}"
        export CORRECTNAV_FIS_LORA_PATH="${lora}" CORRECTNAV_FIS_ADAPTER_PATH="${adapter}"
        export CORRECTNAV_FIS_ABLATION="${fis_ablation}"
        unset CORRECTNAV_FIS_FROZEN_CONFIG
        bash "${ROOT}/scripts/run_correctnav_fis_eval_h800.sh"
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
    (( failed == 0 )) || return 1
  done
  local jsonl=("${EVAL_ROOT}/${trial}/jsonl/"*.jsonl)
  "${PYTHON}" "${ROOT}/scripts/summarize_correctnav_fis_eval_group.py" \
    --jsonl "${jsonl[@]}" --split val_seen --group-label "${group}" \
    --policy-mode "${mode}" --seed "${seed}" --expected-episodes 778 \
    --fis-ablation "${fis_ablation}" \
    --output "${EVAL_ROOT}/${trial}/group_summary.json"
}

wait_for_cache_pipeline
run_fastdtw_compat_audit
run_final_remote_cpu_tests

# Baseline reproduction must be mechanically valid before any multimodal training.
run_eval_wave official4 RGB_OFFICIAL4 42 val_seen_rgb_official4_seed42 "" "" 4 0.45 8 0.20
run_eval_wave single1 G0 42 val_seen_G0_seed42 "" "" 4 0.45 8 0.20

mapfile -t gate_rows < <("${PYTHON}" -c \
  'import json,sys; p=json.load(open(sys.argv[1])); [print(c["name"],c["safety_margin_m"]) for c in p["gate_candidates"]]' \
  "${PLAN}")
for row in "${gate_rows[@]}"; do
  read -r gate_name gate_margin <<<"${row}"
  run_eval_wave single1_zplusm "G1_${gate_name}" 42 \
    "val_seen_${gate_name}_G1_seed42" "" "" 4 0.45 8 "${gate_margin}"
done

GATE_SPEC="${SELECTION_ROOT}/gate_candidates.json"
GATE_SELECTION="${SELECTION_ROOT}/gate_selection.json"
"${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_val_seen_specs.py" \
  --kind gate --plan "${PLAN}" --eval-root "${EVAL_ROOT}" --trial-root "${TRIAL_ROOT}" \
  --expected-shards "${NUM_SHARDS}" --output "${GATE_SPEC}"
"${PYTHON}" "${ROOT}/scripts/select_correctnav_fis_gate_val_seen.py" \
  --specification "${GATE_SPEC}" --expected-episodes 778 --output "${GATE_SELECTION}"
SELECTED_MARGIN="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_candidate"]["safety_margin_m"])' "${GATE_SELECTION}")"

WARMUP_TRIAL=correctnav_fis_projector_warmup_seed42_v1
write_status running "projector_warmup"
wait_for_controller_gpus_idle "projector_warmup" "${GPU_IDS[0]}"
run_training "${WARMUP_TRIAL}" projector_warmup 42 "${GPU_IDS[0]}" "${FEATURE_INDEX_ROOT}/train.jsonl" \
  "" "" "" 4 "${WARMUP_STEPS}"
WARMUP_ADAPTER="${TRIAL_ROOT}/${WARMUP_TRIAL}/best/fis_adapter.pt"
WARMUP_RGB="${TRIAL_ROOT}/${WARMUP_TRIAL}/best/rgb_projector.pt"

write_status running "three_seed_lora_sft"
wait_for_controller_gpus_idle "three_seed_lora_sft" \
  "${GPU_IDS[0]}" "${GPU_IDS[1]}" "${GPU_IDS[2]}"
pids=(); failed=0
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[${index}]}"; gpu="${GPU_IDS[${index}]}"
  run_training "correctnav_fis_lora_sft_seed${seed}_v1" lora_sft "${seed}" "${gpu}" \
    "${FEATURE_INDEX_ROOT}/train.jsonl" "${WARMUP_ADAPTER}" "${WARMUP_RGB}" "" 4 "${LORA_STEPS}" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
(( failed == 0 )) || exit 1

# Predeclared scheduler candidates are evaluated only on full val_seen.
mapfile -t scheduler_rows < <("${PYTHON}" -c \
  'import json,sys; p=json.load(open(sys.argv[1])); [print(c["name"],c["slow_interval"],c["confidence_threshold"],c["max_point_age"]) for c in p["scheduler_candidates"]]' \
  "${PLAN}")
for row in "${scheduler_rows[@]}"; do
  read -r candidate slow confidence age <<<"${row}"
  for seed in "${SEEDS[@]}"; do
    best="${TRIAL_ROOT}/correctnav_fis_lora_sft_seed${seed}_v1/best"
    run_eval_wave fis_single1 "G2_sft_${candidate}" "${seed}" \
      "val_seen_sft_${candidate}_G2_seed${seed}" "${best}/lora" "${best}/fis_adapter.pt" \
      "${slow}" "${confidence}" "${age}" "${SELECTED_MARGIN}"
    run_eval_wave fis_single1_zplusm "G3_sft_${candidate}" "${seed}" \
      "val_seen_sft_${candidate}_G3_seed${seed}" "${best}/lora" "${best}/fis_adapter.pt" \
      "${slow}" "${confidence}" "${age}" "${SELECTED_MARGIN}"
  done
done

SCHEDULER_SPEC="${SELECTION_ROOT}/scheduler_candidates.json"
INITIAL_SELECTION="${SELECTION_ROOT}/initial_sft_selection.json"
"${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_val_seen_specs.py" \
  --kind scheduler --plan "${PLAN}" --eval-root "${EVAL_ROOT}" --trial-root "${TRIAL_ROOT}" \
  --expected-shards "${NUM_SHARDS}" --gate-selection "${GATE_SELECTION}" \
  --output "${SCHEDULER_SPEC}"
"${PYTHON}" "${ROOT}/scripts/select_correctnav_fis_val_seen.py" \
  --candidates-json "${SCHEDULER_SPEC}" --expected-episodes 778 --output "${INITIAL_SELECTION}"
read -r SELECTED_SLOW SELECTED_CONFIDENCE SELECTED_AGE < <("${PYTHON}" -c \
  'import json,sys; s=json.load(open(sys.argv[1]))["selected_candidate"]["settings"]; print(s["slow_interval"],s["confidence_threshold"],s["max_point_age"])' \
  "${INITIAL_SELECTION}")

run_flywheel_wave() {
  local seed="$1" trial="flywheel_round1_seed${seed}"
  local validation="${FLYWHEEL_ROOT}/${trial}/validation.json"
  if [[ -s "${validation}" ]] && "${PYTHON}" -c \
    'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
    "${validation}"; then return; fi
  local best="${TRIAL_ROOT}/correctnav_fis_lora_sft_seed${seed}_v1/best"
  local pool_size="${#GPU_IDS[@]}" start slot shard gpu pid failed=0
  local pids=() batch_gpus=()
  write_status running "train_only_flywheel_seed${seed}"
  for (( start=0; start<NUM_SHARDS; start+=pool_size )); do
    pids=(); batch_gpus=()
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      batch_gpus+=("${GPU_IDS[${slot}]}")
    done
    wait_for_controller_gpus_idle "train_only_flywheel_seed${seed}_shards_${start}" "${batch_gpus[@]}"
    for (( slot=0; slot<pool_size && start+slot<NUM_SHARDS; slot++ )); do
      shard=$((start+slot)); gpu="${GPU_IDS[${slot}]}"
      (
        export CORRECTNAV_FIS_GPU_ID="${gpu}" CORRECTNAV_FIS_SEED="${seed}"
        export CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}" CORRECTNAV_FIS_SHARD_INDEX="${shard}"
        export CORRECTNAV_FIS_LORA_PATH="${best}/lora" CORRECTNAV_FIS_ADAPTER_PATH="${best}/fis_adapter.pt"
        export CORRECTNAV_FIS_MAX_EPISODES=0 CORRECTNAV_FIS_FLYWHEEL_TRIAL="${trial}"
        export CORRECTNAV_FIS_SLOW_INTERVAL="${SELECTED_SLOW}"
        export CORRECTNAV_FIS_CONFIDENCE_THRESHOLD="${SELECTED_CONFIDENCE}"
        export CORRECTNAV_FIS_MAX_POINT_AGE="${SELECTED_AGE}"
        bash "${ROOT}/scripts/run_correctnav_fis_flywheel_h800.sh"
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
    (( failed == 0 )) || return 1
  done
  "${PYTHON}" - "${FLYWHEEL_ROOT}/${trial}" "${NUM_SHARDS}" "${validation}" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]); shards=int(sys.argv[2]); output=Path(sys.argv[3])
paths=sorted((root/"results").glob("shard*of*.json"))
if len(paths)!=shards: raise RuntimeError("flywheel result shard count mismatch")
rows=[json.load(open(p)) for p in paths]
if any(r.get("status")!="complete" or r.get("split")!="train" or r.get("episode_errors")!=0 for r in rows):
    raise RuntimeError("flywheel result contains incomplete/error shards")
if sum(r["episode_count"] for r in rows)!=10819:
    raise RuntimeError("flywheel outcomes do not cover full train")
if sum(r["correction_samples"] for r in rows)<=0:
    raise RuntimeError("flywheel produced zero correction samples")
d={"schema":"nav3r-correctnav-fis-flywheel-validation/v1","status":"complete","split":"train","val_seen_loaded":False,"val_unseen_loaded":False,"episode_count":10819,"correction_samples":sum(r["correction_samples"] for r in rows),"episode_errors":0,"result_json":[str(p.resolve()) for p in paths]}
output.parent.mkdir(parents=True,exist_ok=True); t=output.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,output)
PY
}

for seed in "${SEEDS[@]}"; do
  run_flywheel_wave "${seed}"
  mixed="${FLYWHEEL_ROOT}/flywheel_round1_seed${seed}/mixed_train.jsonl"
  manifest="${FLYWHEEL_ROOT}/flywheel_round1_seed${seed}/mixed_train_manifest.json"
  if [[ ! -s "${manifest}" ]]; then
    correction_args=()
    for shard in "${SHARD_IDS[@]}"; do
      correction_args+=(--correction-jsonl "${FLYWHEEL_ROOT}/flywheel_round1_seed${seed}/indices/corrections_shard${shard}of${NUM_SHARDS}.jsonl")
    done
    "${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_flywheel_index.py" \
      --oracle-index "${FEATURE_INDEX_ROOT}/train.jsonl" "${correction_args[@]}" \
      --correction-repeat 8 --output-jsonl "${mixed}" --manifest-json "${manifest}"
  fi
done

write_status running "three_seed_flywheel_sft"
wait_for_controller_gpus_idle "three_seed_flywheel_sft" \
  "${GPU_IDS[0]}" "${GPU_IDS[1]}" "${GPU_IDS[2]}"
pids=(); failed=0
for index in "${!SEEDS[@]}"; do
  seed="${SEEDS[${index}]}"; gpu="${GPU_IDS[${index}]}"
  initial="${TRIAL_ROOT}/correctnav_fis_lora_sft_seed${seed}_v1/best"
  run_training "correctnav_fis_flywheel_sft_seed${seed}_round1" flywheel_sft "${seed}" "${gpu}" \
    "${FLYWHEEL_ROOT}/flywheel_round1_seed${seed}/mixed_train.jsonl" \
    "${initial}/fis_adapter.pt" "" "${initial}/lora" "${SELECTED_SLOW}" "${FLYWHEEL_STEPS}" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
(( failed == 0 )) || exit 1

for seed in "${SEEDS[@]}"; do
  best="${TRIAL_ROOT}/correctnav_fis_flywheel_sft_seed${seed}_round1/best"
  run_eval_wave fis_single1 G2_flywheel1 "${seed}" "val_seen_flywheel1_G2_seed${seed}" \
    "${best}/lora" "${best}/fis_adapter.pt" "${SELECTED_SLOW}" "${SELECTED_CONFIDENCE}" "${SELECTED_AGE}" "${SELECTED_MARGIN}"
  run_eval_wave fis_single1_zplusm G3_flywheel1 "${seed}" "val_seen_flywheel1_G3_seed${seed}" \
    "${best}/lora" "${best}/fis_adapter.pt" "${SELECTED_SLOW}" "${SELECTED_CONFIDENCE}" "${SELECTED_AGE}" "${SELECTED_MARGIN}"
done

FINAL_SPEC="${SELECTION_ROOT}/flywheel_round_candidates.json"
FINAL_SELECTION="${SELECTION_ROOT}/final_selection.json"
"${PYTHON}" "${ROOT}/scripts/build_correctnav_fis_val_seen_specs.py" \
  --kind flywheel --plan "${PLAN}" --eval-root "${EVAL_ROOT}" --trial-root "${TRIAL_ROOT}" \
  --expected-shards "${NUM_SHARDS}" --gate-selection "${GATE_SELECTION}" \
  --initial-selection "${INITIAL_SELECTION}" --output "${FINAL_SPEC}"
"${PYTHON}" "${ROOT}/scripts/select_correctnav_fis_val_seen.py" \
  --candidates-json "${FINAL_SPEC}" --expected-episodes 778 --output "${FINAL_SELECTION}"

# The handoff document also requires A0-A7. Keep this supplemental diagnostic
# wholly on val_seen; the one-shot val_unseen panel remains exactly G0-G3.
write_status running "val_seen_supplemental_A0_A7_ablation"
SELECTED_ROUND="$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_candidate"]["flywheel_round"])' "${FINAL_SELECTION}")"
for seed in "${SEEDS[@]}"; do
  if [[ "${SELECTED_ROUND}" == 1 ]]; then
    selected_best="${TRIAL_ROOT}/correctnav_fis_flywheel_sft_seed${seed}_round1/best"
  else
    selected_best="${TRIAL_ROOT}/correctnav_fis_lora_sft_seed${seed}_v1/best"
  fi
  # A0 is seed-independent but is intentionally represented in all three
  # paired seed slots. A4/A5 retain the gate while comparing the selected
  # checkpoint against its pre-flywheel parent; A6 disables only the gate.
  for label_mode in \
    "A1_depth_only:depth_only:1" \
    "A2_point_only:point_only:1" \
    "A3_single_system:single_system:1"; do
    IFS=: read -r label ablation ablation_slow <<<"${label_mode}"
    run_eval_wave fis_single1 "${label}" "${seed}" \
      "val_seen_${label}_seed${seed}" \
      "${selected_best}/lora" "${selected_best}/fis_adapter.pt" \
      "${ablation_slow}" "${SELECTED_CONFIDENCE}" "${SELECTED_AGE}" \
      "${SELECTED_MARGIN}" "${ablation}"
  done
  run_eval_wave fis_single1_zplusm A7_zero_point "${seed}" \
    "val_seen_A7_zero_point_seed${seed}" \
    "${selected_best}/lora" "${selected_best}/fis_adapter.pt" \
    "${SELECTED_SLOW}" "${SELECTED_CONFIDENCE}" "${SELECTED_AGE}" \
    "${SELECTED_MARGIN}" zero_point
done

A0_A7_SPEC="${SELECTION_ROOT}/a0_a7_val_seen_specification.json"
A0_A7_SUMMARY="${SELECTION_ROOT}/a0_a7_val_seen_summary.json"
"${PYTHON}" - "${A0_A7_SPEC}" "${EVAL_ROOT}" "${FINAL_SELECTION}" "${NUM_SHARDS}" <<'PY'
import json,os,sys
from pathlib import Path
out=Path(sys.argv[1]); root=Path(sys.argv[2]); selection=json.load(open(sys.argv[3])); shards=int(sys.argv[4])
seeds=(42,123,777)
def paths(trial):
    values=sorted((root/trial/"jsonl").glob("shard*of*.jsonl"))
    if len(values)!=shards: raise RuntimeError(f"A0-A7 shard count mismatch: {trial}")
    return [str(path.resolve()) for path in values]
selected=selection["selected_candidate"]
settings=selected["settings"]
round_number=int(selected.get("flywheel_round",0))
scheduler_name=settings["name"]
if scheduler_name.startswith("sft_"):
    scheduler_name=scheduler_name[len("sft_"):]
ablations={name:{} for name in ("A0","A1","A2","A3","A4","A5","A6","A7")}
protocol_contracts={name:{} for name in ablations}
selected_g2=("G2_flywheel1" if round_number==1 else f"G2_sft_{scheduler_name}")
selected_g3=("G3_flywheel1" if round_number==1 else f"G3_sft_{scheduler_name}")
for seed in seeds:
    ablations["A0"][str(seed)]=paths("val_seen_G0_seed42")
    ablations["A1"][str(seed)]=paths(f"val_seen_A1_depth_only_seed{seed}")
    ablations["A2"][str(seed)]=paths(f"val_seen_A2_point_only_seed{seed}")
    ablations["A3"][str(seed)]=paths(f"val_seen_A3_single_system_seed{seed}")
    ablations["A4"][str(seed)]=paths(
        f"val_seen_flywheel1_G3_seed{seed}" if round_number==1
        else f"val_seen_sft_{scheduler_name}_G3_seed{seed}"
    )
    ablations["A5"][str(seed)]=paths(f"val_seen_sft_{scheduler_name}_G3_seed{seed}")
    ablations["A6"][str(seed)]=paths(
        f"val_seen_flywheel1_G2_seed{seed}" if round_number==1
        else f"val_seen_sft_{scheduler_name}_G2_seed{seed}"
    )
    ablations["A7"][str(seed)]=paths(f"val_seen_A7_zero_point_seed{seed}")
    protocol_contracts["A0"][str(seed)]={"policy_mode":"single1","group_label":"G0","model_seed":42,"fis_ablation":"full"}
    protocol_contracts["A1"][str(seed)]={"policy_mode":"fis_single1","group_label":"A1_depth_only","model_seed":seed,"fis_ablation":"depth_only"}
    protocol_contracts["A2"][str(seed)]={"policy_mode":"fis_single1","group_label":"A2_point_only","model_seed":seed,"fis_ablation":"point_only"}
    protocol_contracts["A3"][str(seed)]={"policy_mode":"fis_single1","group_label":"A3_single_system","model_seed":seed,"fis_ablation":"single_system"}
    protocol_contracts["A4"][str(seed)]={"policy_mode":"fis_single1_zplusm","group_label":selected_g3,"model_seed":seed,"fis_ablation":"full"}
    protocol_contracts["A5"][str(seed)]={"policy_mode":"fis_single1_zplusm","group_label":f"G3_sft_{scheduler_name}","model_seed":seed,"fis_ablation":"full"}
    protocol_contracts["A6"][str(seed)]={"policy_mode":"fis_single1","group_label":selected_g2,"model_seed":seed,"fis_ablation":"full"}
    protocol_contracts["A7"][str(seed)]={"policy_mode":"fis_single1_zplusm","group_label":"A7_zero_point","model_seed":seed,"fis_ablation":"zero_point"}
    for name in protocol_contracts:
        protocol_contracts[name][str(seed)].update({
            "slow_interval":4 if name=="A0" else 1 if name in {"A1","A2","A3"} else int(settings["slow_interval"]),
            "confidence_threshold":0.45 if name=="A0" else float(settings["confidence_threshold"]),
            "max_point_age":8 if name=="A0" else int(settings["max_point_age"]),
            "safety_margin_m":0.20 if name=="A0" else float(settings["safety_margin_m"]),
        })
payload={
 "schema":"nav3r-correctnav-fis-a0-a7-val-seen-specification/v1",
 "status":"complete", "split":"val_seen", "val_unseen_loaded":False,
 "evaluation_seed":42, "seeds":list(seeds), "num_shards":shards,
 "definitions":{
  "A0":"CorrectNav RGB-only",
  "A1":"selected FIS checkpoint with depth only, slow_interval=1",
  "A2":"selected FIS checkpoint with point only, slow_interval=1",
  "A3":"selected FIS checkpoint with depth+point refreshed every step (single-system diagnostic)",
  "A4":"selected complete Fast-in-Slow checkpoint with geometry gate",
  "A5":"pre-flywheel Fast-in-Slow checkpoint with geometry gate",
  "A6":"selected complete Fast-in-Slow checkpoint with geometry gate disabled",
  "A7":"selected complete Fast-in-Slow checkpoint with point tokens zero-masked and geometry gate retained",
 },
 "selected_flywheel_round":round_number,
 "selected_scheduler_name":scheduler_name,
 "selected_settings":{
  "slow_interval":int(settings["slow_interval"]),
  "confidence_threshold":float(settings["confidence_threshold"]),
  "max_point_age":int(settings["max_point_age"]),
  "safety_margin_m":float(selected["settings"]["safety_margin_m"]),
 },
 "ablations":ablations, "protocol_contracts":protocol_contracts,
}
out.parent.mkdir(parents=True,exist_ok=True); t=out.with_suffix(out.suffix+".tmp"); t.write_text(json.dumps(payload,indent=2)+"\n"); os.replace(t,out)
PY
"${PYTHON}" "${ROOT}/scripts/summarize_correctnav_fis_a0_a7_val_seen.py" \
  --specification "${A0_A7_SPEC}" --expected-episodes 778 --output "${A0_A7_SUMMARY}" >/dev/null

FROZEN_CONFIG="${ROOT}/runtime/correctnav/formal_20260811/correctnav_fis_frozen_config.json"
if [[ ! -s "${FROZEN_CONFIG}" ]]; then
  write_status running "strict_asset_audit_before_formal_freeze"
  "${PYTHON}" "${ROOT}/scripts/verify_correctnav_fis_formal_assets.py" \
    --project-root "${ROOT}" \
    --preparation-manifest "${PREPARATION_MANIFEST}" \
    --output "${ASSET_AUDIT}" >/dev/null
  "${PYTHON}" "${ROOT}/scripts/freeze_correctnav_fis_formal_config.py" \
    --selection-json "${FINAL_SELECTION}" --preparation-manifest "${PREPARATION_MANIFEST}" \
    --asset-audit "${ASSET_AUDIT}" --a0-a7-val-seen-summary "${A0_A7_SUMMARY}" \
    --output "${FROZEN_CONFIG}"
fi

write_status running "single_frozen_val_unseen_G0_G1_G2_G3_panel"
export CORRECTNAV_FIS_FROZEN_CONFIG="${FROZEN_CONFIG}"
export CORRECTNAV_FIS_GPU_IDS="${GPU_IDS_TEXT}"
FROZEN_SHA="$(${PYTHON} -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "${FROZEN_CONFIG}")"
PANEL_STATUS="${ROOT}/runtime/correctnav/status/formal_20260811/formal_panel/correctnav_fis_val_unseen_${FROZEN_SHA:0:16}.json"
if [[ ! -s "${PANEL_STATUS}" ]] || [[ "$(${PYTHON} -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "${PANEL_STATUS}")" != complete ]]; then
  bash "${ROOT}/scripts/run_correctnav_fis_formal_panel_h800.sh"
fi

write_status complete "all frozen formal experiments complete; final requirement audit is the last immutable gate"
"${PYTHON}" "${ROOT}/scripts/audit_correctnav_fis_completion.py" \
  --project-root "${ROOT}" \
  --output "${STATUS_ROOT}/correctnav_fis_final_completion_audit.json" >/dev/null
trap - EXIT
