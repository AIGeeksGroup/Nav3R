#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
runner="$root/code/scripts/run_train_mtu3d_ptv3_query_memory_v68_h100.sh"
experiment_root="${OBJECTNAV_V80_OOF_ROOT:-$runtime/ptv3/objectnav_v80_formal_oof12_20260817}"

mkdir -p "$experiment_root"

validate_phase1() {
  "$python" - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
required = {
    "status": "phase1_ready",
    "controls_evaluated": False,
    "external_causal_evaluation_deferred": True,
    "external_fold_evaluated": False,
    "final_causal_evaluation": None,
    "final_causal_records": None,
}
for key, expected in required.items():
    if d.get(key) != expected:
        raise SystemExit(f"phase1 invariant failed: {key}={d.get(key)!r}")
if d.get("overall_gates", {}).get("external_causal_evaluation_deferred") is not True:
    raise SystemExit("phase1 overall deferral gate failed")
PY
}

run_combo() {
  local seed="$1"
  local fold="$2"
  local gpu="$3"
  local phase1="$experiment_root/phase1_v77_seed${seed}_fold${fold}"
  local phase2="$experiment_root/phase2_v80_seed${seed}_fold${fold}"
  local phase1_report="$phase1/training_report.json"
  local phase1_adapter="$phase1/best_adapter_v77.pt"

  if [[ ! -s "$phase1_report" ]]; then
    mkdir -p "$phase1"
    if ! env \
      OBJECTNAV_V68_FUSION_MODE=objectnav_v77 \
      OBJECTNAV_V68_OUTPUT="$phase1" \
      OBJECTNAV_V68_STEPS=1500 \
      OBJECTNAV_V68_SELECTION_INTERVAL=125 \
      OBJECTNAV_V68_BRIDGE_LR=2e-4 \
      OBJECTNAV_V68_GATE_LR=1e-3 \
      OBJECTNAV_V68_RANKING_WEIGHT=0.5 \
      OBJECTNAV_V68_RANKING_MARGIN=0.20 \
      OBJECTNAV_V68_POINT_AUX_WEIGHT=1.0 \
      OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=1.0 \
      OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
      OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
      OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
      OBJECTNAV_V68_DEFER_EXTERNAL_CAUSAL_EVALUATION=1 \
      bash "$runner" "$seed" "$gpu" "$fold" \
      > "$phase1/launcher.log" 2>&1; then
      return 1
    fi
  fi
  if ! validate_phase1 "$phase1_report"; then
    return 1
  fi
  if [[ ! -s "$phase1_adapter" ]]; then
    return 1
  fi

  if [[ ! -s "$phase2/training_report.json" ]]; then
    mkdir -p "$phase2"
    set +e
    env \
      OBJECTNAV_V68_FUSION_MODE=objectnav_v80 \
      OBJECTNAV_V68_OUTPUT="$phase2" \
      OBJECTNAV_V68_STEPS=750 \
      OBJECTNAV_V68_SELECTION_INTERVAL=50 \
      OBJECTNAV_V68_BRIDGE_LR=5e-3 \
      OBJECTNAV_V68_GATE_LR=5e-4 \
      OBJECTNAV_V68_RANKING_WEIGHT=1.0 \
      OBJECTNAV_V68_RANKING_MARGIN=0.20 \
      OBJECTNAV_V68_POINT_AUX_WEIGHT=0 \
      OBJECTNAV_V68_SEMANTIC_AUX_WEIGHT=0 \
      OBJECTNAV_V68_GROUND_LOSS_WEIGHT=1.0 \
      OBJECTNAV_V68_DECISION_LOSS_WEIGHT=1.0 \
      OBJECTNAV_V68_CHECKPOINT_SELECTION=joint_ground_loss \
      OBJECTNAV_V68_INITIAL_POINT_MEMORY_ADAPTER="$phase1_adapter" \
      OBJECTNAV_V68_INITIAL_POINT_MEMORY_REPORT="$phase1_report" \
      bash "$runner" "$seed" "$gpu" "$fold" \
      > "$phase2/launcher.log" 2>&1
    local phase2_rc=$?
    set -e
    printf '%s\t%s\t%s\t%s\n' "$seed" "$fold" "$gpu" "$phase2_rc" \
      >> "$experiment_root/phase2_exit_codes.tsv"
  fi
}

run_lane() {
  local gpu="$1"
  local -a combinations
  case "$gpu" in
    1) combinations=("42:1" "123:3") ;;
    2) combinations=("42:2" "123:4") ;;
    3) combinations=("42:3" "777:1") ;;
    5) combinations=("123:1" "777:3") ;;
    6) combinations=("123:2" "777:4") ;;
    7) combinations=("42:4" "777:2") ;;
    *) return 2 ;;
  esac
  local item seed fold
  for item in "${combinations[@]}"; do
    seed="${item%%:*}"
    fold="${item##*:}"
    if ! run_combo "$seed" "$fold" "$gpu"; then
      printf '%s\t%s\t%s\tphase1_or_protocol_failure\n' \
        "$seed" "$fold" "$gpu" >> "$experiment_root/lane_failures.tsv"
    fi
  done
}

pids=()
for gpu in 1 2 3 5 6 7; do
  run_lane "$gpu" > "$experiment_root/lane_gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

master_rc=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    master_rc=1
  fi
done
exit "$master_rc"
