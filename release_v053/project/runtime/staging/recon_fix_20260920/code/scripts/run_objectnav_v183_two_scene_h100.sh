#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
evidence="$root/runtime/staging/v183_active_class_safe_20260823/evidence"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
prereg="$evidence/v183_objectnav_two_scene_preregistration.json"
out="${OBJECTNAV_V183_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/v183_active_class_safe_two_scene_r1_20260823}"
indices=200,203

test ! -e "$out"
for file in "$selection" "$aggregate" "$task" "$adapter" "$report" "$mechanism" "$prereg"; do
  test -s "$file"
done
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
test "$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")" = 123

"$python" - "$code" "$prereg" <<'PY'
import hashlib,json,pathlib,sys
code=pathlib.Path(sys.argv[1]); prereg=pathlib.Path(sys.argv[2])
payload=json.loads(prereg.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in payload['code_sha256'].items():
    actual=sha(code/name)
    if actual != expected:
        raise SystemExit(f'code SHA drift for {name}: {actual} != {expected}')
PY

mkdir -p "$out/logs"
cp "$prereg" "$out/preregistration.json"

run_job() {
  local label="$1" policy="$2" gpu="$3" active="$4"
  local target="$out/$label" mechanism_arg="" report_arg="" aggregate_arg=""
  if [[ "$active" == 1 ]]; then
    mechanism_arg="$mechanism"
    report_arg="$report"
    aggregate_arg="$aggregate"
  fi
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_job baseline mtu3d_baseline "${OBJECTNAV_V183_BASELINE_GPU:-4}" 0 & p0=$!
run_job correct nav3r_zplusm_mtu3d "${OBJECTNAV_V183_CORRECT_GPU:-5}" 1 & p1=$!
failed=0
for pid in "$p0" "$p1"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

"$python" "$code/scripts/analyze_objectnav_v183_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v183 baseline/correct two-scene pilot: COMPLETE\n'
