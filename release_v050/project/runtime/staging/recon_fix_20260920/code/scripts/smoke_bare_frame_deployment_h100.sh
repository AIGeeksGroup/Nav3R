#!/usr/bin/env bash
# bare_frame deployment-side smoke (GPU 5 only, minutes, < 15 GB). Never launches formal runs.
#  C. launcher guards (no GPU): OBJECTNAV_V182B_BARE_ADAPTER=1 + a (dummy) task adapter -> exit 2;
#     OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 without OBJECTNAV_V26_CHAIN_SMOKE=1 -> exit 2.
#  B. negative: flag ON with the ORIGINAL (v132-frame) v182 seed-123 adapter -> the worker must fail
#     closed on the adapter's shared task-adapter identity before any navigation (0 records).
#  A. legacy chain smoke: flag OFF, ORIGINAL v182 seed-123 adapter + v183 -> behaves exactly as
#     before (one official-train episode, 20 steps, CHAIN_SMOKE=1). Regression of existing modes.
#  D. POSITIVE pipeline smoke of the v182b path (round 2): fixture from the trainer agent's REAL bare
#     smoke checkpoint -> E4 offline gate evaluator on GPU 5 (real runtime v183 rule per row) ->
#     build_v182b_deployment_provenance.py --pipeline-smoke --e4-evaluation -> smoke E5 package
#     (--pipeline-smoke-package, preflight --tests-only) -> launcher with the package worker_entry
#     wrapper, OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1, one train
#     episode, 20 steps; records must carry the bare v182b/v183 acceptance schemas with
#     pipeline_smoke_only=true and one audit row per decision.
# Everything is written under $OUT (a NEW bare_*20260918* dir); the log of this script itself goes to
# $OUT/smoke.log when run through `bash ... > $OUT/smoke.log`.
set -uo pipefail
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R=$root/runtime
S=$R/staging/bare_frame_20260918/code
OUT=${1:-$R/objectnav_hm3d_v2/bare_deploy_smoke_r3_20260918}
GPU=${SMOKE_GPU:-5}
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
[[ "$GPU" == "5" ]] || { echo "smokes may use GPU 5 only" >&2; exit 2; }
[[ "$(basename "$OUT")" == bare_*20260918* ]] || { echo "OUT must be a new bare_*20260918* dir" >&2; exit 2; }
mkdir -p "$OUT"
common=(OBJECTNAV_V26_CODE_ROOT="$S"
  OBJECTNAV_V26_EVAL_SELECTION="$R/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822/train_selection2.json"
  OBJECTNAV_V26_EVAL_SPLIT=train OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER=
  OBJECTNAV_V26_ADAPTER_REPORT="$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/training_report.json"
  OBJECTNAV_V182_AGGREGATE_REPORT="$R/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1
  OBJECTNAV_V183_MECHANISM_REPORT="$R/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 OBJECTNAV_V26_MAX_STEPS=20 OBJECTNAV_V26_CHAIN_SMOKE=1
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="$GPU" OBJECTNAV_V26_HABITAT_GPU_INDEX=0
  NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4)
adapter=$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt
launcher=$S/scripts/run_objectnav_v26_eval_h100.sh

SKIP_LEGACY=${SMOKE_SKIP_LEGACY:-0}   # 1 = skip C/B/A (resume the positive smoke)
REUSE_E4=${SMOKE_REUSE_E4:-0}         # 1 = reuse an existing fixture + E4 output under $OUT
rc=skipped
if [[ "$SKIP_LEGACY" != "1" ]]; then
echo "== C. launcher guards (no GPU)"
dummy_task_adapter="$OUT/dummy_task_adapter.pt"; printf 'not-a-checkpoint\n' > "$dummy_task_adapter"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V26_TASK_ADAPTER="$dummy_task_adapter" \
  OBJECTNAV_V26_EVAL_ROOT="$OUT/guard" bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/guard.log" 2>&1
echo "guard(task adapter) exit=$? (expect 2): $(tail -1 "$OUT/guard.log")"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 OBJECTNAV_V26_CHAIN_SMOKE=0 OBJECTNAV_V26_MAX_STEPS=500 \
  OBJECTNAV_V26_EVAL_ROOT="$OUT/guard2" bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/guard2.log" 2>&1
echo "guard(smoke flag without chain smoke) exit=$? (expect 2): $(tail -1 "$OUT/guard2.log")"

echo "== B. negative v182b flag on the original adapter (fail closed at worker start)"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V26_EVAL_ROOT="$OUT/negative" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/negative.log" 2>&1
echo "negative exit=$? (expect nonzero)"
echo "worker stderr: $(grep -rho 'RuntimeError: v182b bare adapter must not carry a shared task-adapter identity' "$OUT/negative" | head -1)"
echo "negative records written: $(ls "$OUT/negative/rollout" 2>/dev/null | grep -c records_ || true) (expect 0)"

echo "== A. legacy chain smoke (flag off) on GPU $GPU"
start=$(date +%s)
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=0 OBJECTNAV_V26_EVAL_ROOT="$OUT/legacy" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/legacy.log" 2>&1
rc=$?; echo "legacy exit=$rc (expect 0) in $(( $(date +%s) - start )) s"
python3 - "$OUT/legacy/rollout" <<'PY'
import json,sys,glob
rows=[json.loads(l) for f in glob.glob(sys.argv[1]+"/records_*.jsonl") for l in open(f) if l.strip()]
for x in rows:
    print(json.dumps(dict(status=x["status"],policy=x["policy"],steps=x["steps"],decisions=x["decision_count"],
        adapter_kind=x["point_adapter_kind"],task_adapter=x["shared_task_adapter"],
        v182_acceptance=(x["v182_runtime_acceptance"] or {}).get("schema"),v183_acceptance=(x["v183_runtime_acceptance"] or {}).get("schema"),
        v183_audits=[ (d["details"].get("v183_active_class_safe_audit") or {}).get("accept_point_branch") for d in x["decision_trace"] if d.get("details")])))
PY

fi  # SKIP_LEGACY

echo "== D. POSITIVE v182b pipeline smoke (fixture from the trainer's REAL bare smoke gate)"
smoke_gate_dir=${SMOKE_V182B_GATE_DIR:-$R/ptv3/bare_v182b_smoke_r1_20260918/gate}
smoke_source_dir=${SMOKE_V182B_SOURCE_DIR:-$R/ptv3/bare_v182b_smoke_r1_20260918/source}
capture=${SMOKE_CAPTURE:-$R/objectnav_hm3d_v2/bare_onpolicy_capture_smoke_r1_20260918}
label=$capture/teacher_labels_complete2.jsonl
scenes=$(python3 -c "import json,sys;print(','.join(sorted({json.loads(l)['scene_id'] for l in open(sys.argv[1]) if l.strip()})))" "$label")
fixture=$OUT/bare_v182b_smoke_fixture_20260918
export PYTHONPATH="$S:$S/third_party/MTU3D"
rc_e4=reused
if [[ "$REUSE_E4" != "1" ]]; then
"$PY" "$S/scripts/bare_frame_package/make_v182b_dryrun_fixture.py" --runtime-root "$R" --from-v182b-smoke "$smoke_gate_dir" \
  --confirmation-scenes "$scenes" --output "$fixture" > "$OUT/fixture.log" 2>&1
echo "fixture exit=$? (expect 0): $(tail -c 300 "$OUT/fixture.log" | tr '\n' ' ')"
echo "-- D1. E4 offline gate evaluator on GPU $GPU (exploratory role: smoke checkpoint declares no confirmation scenes)"
start=$(date +%s)
E4_OUT="$OUT/bare_e4_smoke_20260918" E4_TAG=v182b_smoke E4_SOURCE="$smoke_source_dir/best_source_v182b.pt" E4_GATE="$fixture/seed123/best_adapter_v182b.pt" \
  E4_CAPTURE="$capture" E4_LABEL="$label" E4_GPU="$GPU" E4_EXPLORATORY=1 \
  bash "$S/scripts/launch_e4_offline_gate_smoke_h100.sh" > "$OUT/e4.log" 2>&1
rc_e4=$?; echo "E4 exit=$rc_e4 (expect 0) in $(( $(date +%s) - start )) s: $(tail -1 "$OUT/e4.log")"
fi
e4_json=$OUT/bare_e4_smoke_20260918/e4_smoke_v182b_smoke.json
echo "-- D2. provenance builder (--pipeline-smoke --e4-evaluation, shared Phase-A source policy)"
prov_dir=$OUT/bare_provenance_smoke_20260918
"$PY" "$S/scripts/build_v182b_deployment_provenance.py" --seed-dir 42="$fixture/seed42" --seed-dir 123="$fixture/seed123" --seed-dir 777="$fixture/seed777" \
  --phase-a-source-policy shared --e4-evaluation "$e4_json" --bootstrap-resamples 2000 --pipeline-smoke --output-dir "$prov_dir" --overwrite > "$OUT/provenance.log" 2>&1
echo "provenance exit=$? (expect 0)"
python3 - "$prov_dir/deployment_provenance.json" "$prov_dir/v182b_bare_mechanism_report.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); m=json.load(open(sys.argv[2]))
print(json.dumps(dict(selected_seed=p["selected_seed"],pipeline_smoke_only=p["pipeline_smoke_only"],phase_a_source_policy=p["phase_a_source_policy"],
    mechanism_evidence=p["mechanism_report"]["evidence_source"],v183_preview_schema=(p["v183_runtime_acceptance_preview"] or {}).get("schema"),
    gates_waived=(p["v183_runtime_acceptance_preview"] or {}).get("gates_waived_for_pipeline_smoke"),
    replay_matches_runtime=m["integrity"]["deployed_rule_replay_matches_runtime_every_record"],records=m["record_count"],scenes=m["scene_count"],
    runtime_summary=m["runtime_rule_recorded_summary"],deployed=m["predeclared_rule_replays"]["abstain_early_object_open_late_frontier_margin_at_least_0.025"]),indent=1))
PY
echo "-- D3. smoke E5 package (--pipeline-smoke-package) + preflight --tests-only"
"$PY" "$S/scripts/make_bare_frame_nav_package.py" --experiment e5 --provenance "$prov_dir/deployment_provenance.json" --arms bare nav3r_new \
  --pipeline-smoke-package --output-root "$OUT" --revision "${SMOKE_PKG_REV:-smoke_r1}" > "$OUT/package.log" 2>&1
echo "package exit=$? (expect 0): $(grep -o '"created": "[^"]*"' "$OUT/package.log")"
pkg=$OUT/bare_e5_panel66_20260918_${SMOKE_PKG_REV:-smoke_r1}
( cd "$pkg" && "$PY" preflight.py --tests-only > "$OUT/package_preflight.log" 2>&1 ); echo "package preflight exit=$? (expect 0): $(tail -1 "$OUT/package_preflight.log")"
echo "-- D4. launcher through the package worker_entry (flag on, pipeline smoke, arm nav3r_new, 20 steps)"
spec=$(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(json.dumps(c['arms']['nav3r_new'],sort_keys=True))" "$pkg/package_config.json")
start=$(date +%s)
sed 's#--worker-script "$code/scripts/mtu3d_objectnav_worker.py"#--worker-script "$NAV3R_BARE_WORKER"#' "$launcher" > "$OUT/launcher_wrapped.sh"
grep -c 'NAV3R_BARE_WORKER' "$OUT/launcher_wrapped.sh" | xargs -I{} echo "launcher worker-script substitutions: {} (expect 1)"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=1 OBJECTNAV_V26_EVAL_ROOT="$OUT/positive${SMOKE_PKG_REV:+_$SMOKE_PKG_REV}" \
  OBJECTNAV_V26_ADAPTER_REPORT="$fixture/seed123/training_report.json" OBJECTNAV_V182_AGGREGATE_REPORT="$prov_dir/v182b_three_seed_aggregate.json" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 OBJECTNAV_V183_MECHANISM_REPORT="$prov_dir/v182b_bare_mechanism_report.json" \
  NAV3R_BARE_ARM=nav3r_new NAV3R_BARE_ARM_SPEC="$spec" NAV3R_BARE_WORKER="$pkg/worker_entry.py" NAV3R_BARE_AUDIT_PATH="$OUT/positive${SMOKE_PKG_REV:+_$SMOKE_PKG_REV}/actual_execution_audit.jsonl" \
  bash "$OUT/launcher_wrapped.sh" nav3r_zplusm_mtu3d "$fixture/seed123/best_adapter_v182b.pt" "$GPU" 0 rollout > "$OUT/positive.log" 2>&1
rc_pos=$?; echo "positive exit=$rc_pos (expect 0) in $(( $(date +%s) - start )) s"
python3 - "$OUT/positive${SMOKE_PKG_REV:+_$SMOKE_PKG_REV}/rollout" "$OUT/positive${SMOKE_PKG_REV:+_$SMOKE_PKG_REV}/actual_execution_audit.jsonl" <<'PY'
import json,sys,glob,os
rows=[json.loads(l) for f in glob.glob(sys.argv[1]+"/records_*.jsonl") for l in open(f) if l.strip()]
audit=[json.loads(l) for l in open(sys.argv[2])] if os.path.exists(sys.argv[2]) else []
for x in rows:
    a=x["v182_runtime_acceptance"] or {}; b=x["v183_runtime_acceptance"] or {}
    print(json.dumps(dict(status=x["status"],policy=x["policy"],steps=x["steps"],decisions=x["decision_count"],adapter_kind=x["point_adapter_kind"],
        task_adapter=x["shared_task_adapter"],v182_acceptance=a.get("schema"),v182_smoke=a.get("pipeline_smoke_only"),v182_frame=a.get("reference_frame"),
        v183_acceptance=b.get("schema"),v183_smoke=b.get("pipeline_smoke_only"),v183_bound=b.get("bound_adapter_sha256","")[:12],v183_evidence=b.get("evidence_source"),
        audit_rows=len(audit),audit_ok=all(r[k] is True for r in audit for k in ("task_adapter_absent","baseline_ground_exact_native","baseline_decision_exact_native","final_ground_exact_expected_branch","frozen_versions_unchanged","no_gradient_graph")),
        audit_smoke=[r.get("pipeline_smoke_only") for r in audit][:1],audit_decisions=sorted({r["decision_index"] for r in audit}))))
PY
echo "SMOKE DONE rc_legacy=$rc rc_e4=$rc_e4 rc_positive=$rc_pos"
