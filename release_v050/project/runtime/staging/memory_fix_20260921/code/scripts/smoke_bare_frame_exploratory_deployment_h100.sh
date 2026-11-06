#!/usr/bin/env bash
# bare_frame EXPLORATORY (E5X, NOT confirmatory) deployment-chain smoke on ONE GPU (minutes, < 15 GB).
# Never launches formal runs; every output goes under $OUT (a NEW bare_*20260919* dir).
#  X0. launcher guard (no GPU): OBJECTNAV_V182B_EXPLORATORY=1 without OBJECTNAV_V182B_BARE_ADAPTER=1 -> exit 2.
#  X1. exploratory + pipeline-smoke provenance from the REAL R0S2 seed dirs, the REAL E4b seed-777 output and
#      the E4b seed aggregate (build_v182b_deployment_provenance.py --exploratory-seed 777 --pipeline-smoke
#      --verify-e4-cache-sha256).  --pipeline-smoke is what waives the t>=4 Decision-change gate (45 % for
#      seed 777) that the exploratory mode itself keeps; the outputs are therefore marked BOTH exploratory
#      and pipeline_smoke_only and can never pass as evidence.
#  X2. negative: the launcher with the flag OFF (OBJECTNAV_V182B_EXPLORATORY=0) on this exploratory provenance
#      must fail closed in the worker before any navigation (0 records).
#  X3. smoke E5X package (make_bare_frame_nav_package.py --exploratory --pipeline-smoke-package, arms bare nav3r_new) + preflight
#      --tests-only; plus an exploratory dry-run with the lead's exact-bare tolerance (package unit tests in the
#      real E5X configuration) and a confirmatory dry-run regression on the round-2 smoke provenance.
#  X4. positive: launcher through the package worker_entry with OBJECTNAV_V182B_BARE_ADAPTER=1
#      OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 OBJECTNAV_V26_CHAIN_SMOKE=1, one official
#      TRAIN episode, 20 steps (the chain smoke is train-only by construction); records must carry both bare
#      acceptance schemas with exploratory_best_seed=true / confirmatory=false, task adapter None, one audit row
#      per decision with exploratory_best_seed=true.
set -uo pipefail
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R=$root/runtime
S=$R/staging/bare_frame_20260918/code
OUT=${1:-$R/objectnav_hm3d_v2/bare_deploy_smoke_e5x_20260919}
GPU=${SMOKE_GPU:-5}
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
case "$GPU" in 5|6|7) ;; *) echo "smokes may use GPU 5, 6 or 7 only" >&2; exit 2;; esac
[[ "$(basename "$OUT")" == bare_*20260919* ]] || { echo "OUT must be a new bare_*20260919* dir" >&2; exit 2; }
mkdir -p "$OUT"
export PYTHONPATH="$S:$S/third_party/MTU3D"

seed_root=$R/ptv3
gate() { echo "$seed_root/bare_v182b_R0S2_L0_seed$1_20260919/gate"; }
source_dir() { echo "$seed_root/bare_v182b_R0S2_L0_seed$1_20260919/source"; }
e4_dir=$R/ptv3/bare_e4b_offline_gate_20260919_r1/R0S2
e4_json=$e4_dir/seed777.json
e4_aggregate=$e4_dir/aggregate.json
reason=${SMOKE_REASON:-"lead-approved 2026-09-19 exploratory 66-panel: the preregistered median seed 42 failed the E4b offline gate; seed 777 (best, NOT median) showed an object-class offline gain; this run exists only to decide whether to continue"}
launcher=$S/scripts/run_objectnav_v26_eval_h100.sh
common=(OBJECTNAV_V26_CODE_ROOT="$S"
  OBJECTNAV_V26_EVAL_SELECTION="$R/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822/train_selection2.json"
  OBJECTNAV_V26_EVAL_SPLIT=train OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER=
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 OBJECTNAV_V26_MAX_STEPS=20 OBJECTNAV_V26_CHAIN_SMOKE=1
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="$GPU" OBJECTNAV_V26_HABITAT_GPU_INDEX=0
  NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4)
adapter=$(gate 777)/best_adapter_v182b.pt

echo "== X0. launcher guard (no GPU): exploratory env without the bare-adapter env"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=0 OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V26_EVAL_ROOT="$OUT/guard_x0" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/guard_x0.log" 2>&1
echo "guard exit=$? (expect 2): $(tail -1 "$OUT/guard_x0.log")"

echo "== X1. exploratory + pipeline-smoke provenance (REAL seed dirs, REAL E4b seed777, E4b aggregate)"
prov_dir=$OUT/bare_provenance_e5x_smoke_20260919
"$PY" "$S/scripts/build_v182b_deployment_provenance.py" \
  --seed-dir 42="$(gate 42)" --seed-dir 123="$(gate 123)" --seed-dir 777="$(gate 777)" \
  --source-dir 42="$(source_dir 42)" --source-dir 123="$(source_dir 123)" --source-dir 777="$(source_dir 777)" \
  --phase-a-source-policy per_seed --e4-evaluation "$e4_json" --e4-seed-aggregate "$e4_aggregate" --verify-e4-cache-sha256 \
  --exploratory-seed 777 --exploratory-reason "$reason" --bootstrap-resamples 2000 --pipeline-smoke \
  --output-dir "$prov_dir" --overwrite > "$OUT/provenance_smoke.log" 2>&1
echo "provenance exit=$? (expect 0)"
python3 - "$prov_dir/deployment_provenance.json" "$prov_dir/v182b_bare_mechanism_report.json" "$prov_dir/v182b_three_seed_aggregate.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); m=json.load(open(sys.argv[2])); a=json.load(open(sys.argv[3]))
print(json.dumps(dict(selected_seed=p["selected_seed"],selected_by=p["selected_by"],exploratory=p["exploratory"],confirmatory=p["confirmatory"],
    pipeline_smoke_only=p["pipeline_smoke_only"],preregistered_median_seed=p["preregistered_median_seed"],banner=p["not_confirmatory_banner"][:40],
    aggregate_passed=a["passed"],aggregate_integrity=a["integrity_checks_passed"],aggregate_efficacy_failed=a["efficacy_checks_failed"],
    mechanism_gates=m["preregistered_gate_results"],change_rate_t4=m["decision_prediction_change_rate_from_decision_4"],records=m["record_count"],scenes=m["scene_count"],
    exploratory_efficacy_failed=m["exploratory_efficacy_gates_failed"],integrity_gate_results=m["exploratory_integrity_gate_results"],
    cache_sha=m["evidence"]["cache_sha256_verification"],
    v182_preview={k:p["worker_runtime_acceptance_preview"].get(k) for k in ("exploratory_best_seed","confirmatory","selected_by","preregistered_median_seed","pipeline_smoke_only")},
    v183_preview={k:(p["v183_runtime_acceptance_preview"] or {}).get(k) for k in ("exploratory_best_seed","confirmatory","gates_waived_for_exploratory","gates_waived_for_pipeline_smoke","efficacy_gates_failed_informational")},
    env=p["launcher_environment"]),indent=1))
PY

echo "== X2. negative: flag OFF on exploratory provenance (fail closed before navigation)"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 OBJECTNAV_V182B_EXPLORATORY=0 OBJECTNAV_V26_EVAL_ROOT="$OUT/negative_x2" \
  OBJECTNAV_V26_ADAPTER_REPORT="$(gate 777)/training_report.json" OBJECTNAV_V182_AGGREGATE_REPORT="$prov_dir/v182b_three_seed_aggregate.json" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 OBJECTNAV_V183_MECHANISM_REPORT="$prov_dir/v182b_bare_mechanism_report.json" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/negative_x2.log" 2>&1
echo "negative exit=$? (expect nonzero)"
echo "worker stderr: $(grep -rho 'RuntimeError: v182b aggregate is exploratory (NOT_CONFIRMATORY); refused without --allow-v182b-exploratory-provenance' "$OUT/negative_x2" "$OUT/negative_x2.log" 2>/dev/null | head -1)"
echo "negative records written: $(ls "$OUT/negative_x2/rollout" 2>/dev/null | grep -c records_ || true) (expect 0)"

echo "== X3. smoke E5X package (--exploratory --pipeline-smoke-package) + preflight --tests-only"
pkg_rev=${SMOKE_PKG_REV:-smoke_r1}
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --exploratory --provenance "$prov_dir/deployment_provenance.json" \
  --arms bare nav3r_new --pipeline-smoke-package --output-root "$OUT" --revision "$pkg_rev" > "$OUT/package_x3.log" 2>&1
echo "package exit=$? (expect 0): $(grep -o '"created": "[^"]*"' "$OUT/package_x3.log") $(grep -o '"role": "[^"]*"' "$OUT/package_x3.log" | head -1)"
pkg=$OUT/bare_e5x_panel66_20260919_$pkg_rev
( cd "$pkg" && "$PY" preflight.py --tests-only > "$OUT/package_preflight_x3.log" 2>&1 ); echo "package preflight exit=$? (expect 0): $(tail -1 "$OUT/package_preflight_x3.log")"
echo "-- X3b. exploratory dry-run with the lead's tolerance (real E5X configuration, tests only, nothing created)"
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --exploratory --provenance "$prov_dir/deployment_provenance.json" \
  --exact-bare-tolerance-pp 1.5152 --exact-bare-tolerance-basis "one_of_66_episodes; E1 bare records; measured cross-process agreement re-checked at E1 completion" \
  --dry-run --run-tests --allow-synthetic-provenance > "$OUT/package_dryrun_x3b.log" 2>&1
echo "exploratory dry-run exit=$? (expect 0): $(grep -o '"package_unit_tests_exit_code": [0-9]*' "$OUT/package_dryrun_x3b.log") $(grep -o '"would_create": "[^"]*"' "$OUT/package_dryrun_x3b.log")"
echo "-- X3c. exploratory flag on confirmatory-style provenance must be refused; exploratory provenance without the flag must be refused"
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --provenance "$prov_dir/deployment_provenance.json" --dry-run --allow-synthetic-provenance > "$OUT/package_refuse_noflag.log" 2>&1
echo "no-flag exit=$? (expect nonzero): $(tail -1 "$OUT/package_refuse_noflag.log")"
old_prov=$R/objectnav_hm3d_v2/bare_deploy_smoke_r3_20260918/bare_provenance_smoke_20260918/deployment_provenance.json
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --exploratory --provenance "$old_prov" --dry-run --allow-synthetic-provenance > "$OUT/package_refuse_flag_on_confirmatory.log" 2>&1
echo "flag-on-confirmatory exit=$? (expect nonzero): $(tail -1 "$OUT/package_refuse_flag_on_confirmatory.log")"
echo "-- X3d. confirmatory dry-run regression (round-2 smoke provenance, non-exploratory package tests)"
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --provenance "$old_prov" --dry-run --run-tests --allow-synthetic-provenance > "$OUT/package_dryrun_confirmatory.log" 2>&1
echo "confirmatory dry-run exit=$? (expect 0): $(grep -o '"package_unit_tests_exit_code": [0-9]*' "$OUT/package_dryrun_confirmatory.log")"

echo "== X4. positive: launcher through the E5X package worker_entry (flags on, pipeline smoke, arm nav3r_new, 20 steps, GPU $GPU)"
spec=$(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(json.dumps(c['arms']['nav3r_new'],sort_keys=True))" "$pkg/package_config.json")
sed 's#--worker-script "$code/scripts/mtu3d_objectnav_worker.py"#--worker-script "$NAV3R_BARE_WORKER"#' "$launcher" > "$OUT/launcher_wrapped.sh"
grep -c 'NAV3R_BARE_WORKER' "$OUT/launcher_wrapped.sh" | xargs -I{} echo "launcher worker-script substitutions: {} (expect 1)"
pos=$OUT/positive_x4_$pkg_rev
start=$(date +%s)
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 OBJECTNAV_V26_EVAL_ROOT="$pos" \
  OBJECTNAV_V26_ADAPTER_REPORT="$(gate 777)/training_report.json" OBJECTNAV_V182_AGGREGATE_REPORT="$prov_dir/v182b_three_seed_aggregate.json" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 OBJECTNAV_V183_MECHANISM_REPORT="$prov_dir/v182b_bare_mechanism_report.json" \
  NAV3R_BARE_ARM=nav3r_new NAV3R_BARE_ARM_SPEC="$spec" NAV3R_BARE_WORKER="$pkg/worker_entry.py" NAV3R_BARE_AUDIT_PATH="$pos/actual_execution_audit.jsonl" \
  bash "$OUT/launcher_wrapped.sh" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/positive_x4.log" 2>&1
rc_pos=$?; echo "positive exit=$rc_pos (expect 0) in $(( $(date +%s) - start )) s"
python3 - "$pos/rollout" "$pos/actual_execution_audit.jsonl" <<'PY'
import json,sys,glob,os
rows=[json.loads(l) for f in glob.glob(sys.argv[1]+"/records_*.jsonl") for l in open(f) if l.strip()]
audit=[json.loads(l) for l in open(sys.argv[2])] if os.path.exists(sys.argv[2]) else []
inv=("task_adapter_absent","baseline_ground_exact_native","baseline_decision_exact_native","final_ground_exact_expected_branch","frozen_versions_unchanged","no_gradient_graph")
for x in rows:
    a=x["v182_runtime_acceptance"] or {}; b=x["v183_runtime_acceptance"] or {}
    print(json.dumps(dict(status=x["status"],policy=x["policy"],steps=x["steps"],decisions=x["decision_count"],adapter_kind=x["point_adapter_kind"],
        task_adapter=x["shared_task_adapter"],adapter_sha=x["point_adapter_checkpoint_sha256"][:12],
        v182_acceptance=a.get("schema"),v182_exploratory=a.get("exploratory_best_seed"),v182_confirmatory=a.get("confirmatory"),v182_selected_by=a.get("selected_by"),
        v182_median=a.get("preregistered_median_seed"),v182_seed=a.get("seed"),v182_smoke=a.get("pipeline_smoke_only"),
        v183_acceptance=b.get("schema"),v183_exploratory=b.get("exploratory_best_seed"),v183_confirmatory=b.get("confirmatory"),v183_waived=b.get("gates_waived_for_exploratory"),
        v183_bound=b.get("bound_adapter_sha256","")[:12],v183_evidence=b.get("evidence_source"),
        v183_trace=[(d["details"].get("v183_active_class_safe_audit") or {}).get("accept_point_branch") for d in x["decision_trace"] if d.get("details")],
        audit_rows=len(audit),audit_ok=all(r[k] is True for r in audit for k in inv),
        audit_exploratory=sorted({r.get("exploratory_best_seed") for r in audit}),audit_confirmatory=sorted({r.get("confirmatory") for r in audit}),
        audit_task_adapter_absent=all(r["task_adapter_absent"] for r in audit),audit_smoke=sorted({r.get("pipeline_smoke_only") for r in audit}),
        audit_decisions=sorted({r["decision_index"] for r in audit}))))
PY
echo "SMOKE DONE rc_positive=$rc_pos"
