#!/usr/bin/env bash
# bare_frame E5X one-episode GPU chain smoke of the REAL exploratory provenance (Decision-change gate mode
# DESCRIPTIVE, E3_DECISIONS r5) through the REAL package's worker_entry, on ONE GPU (5/6/7), short step budget.
# Never launches formal runs; writes only under $OUT (a NEW bare_*20260919* dir); the package directory is
# never written to (records/audit rows go to $OUT, not to <package>/runs).
#  N1. negative: launcher with OBJECTNAV_V182B_EXPLORATORY=0 on the real exploratory/descriptive provenance
#      -> the worker must refuse before any navigation (0 records).
#  N2. negative: OBJECTNAV_V182B_BARE_ADAPTER=0 with the exploratory env -> launcher guard exit 2 (no GPU).
#  P1. positive: OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=0
#      OBJECTNAV_V26_CHAIN_SMOKE=1 (one official-TRAIN episode, 20 steps), arm nav3r_new spec + worker_entry of the
#      real package: the record must carry both bare acceptance schemas with exploratory_best_seed=true,
#      confirmatory=false, decision_change_gate_mode=descriptive (v183 acceptance: gates_descriptive_not_enforced,
#      hard_gate_enforced_instead=deployed_decision_exact_baseline_every_record), task adapter None at every
#      decision, one audit row per decision with exploratory_best_seed=true and final_decision_exact_native=true.
set -uo pipefail
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R=$root/runtime
S=$R/staging/bare_frame_20260918/code
PROV_DIR=${PROV_DIR:-$R/ptv3/bare_v182b_provenance_exploratory_seed777_20260919_r2}
PKG=${PKG:-$R/publication/bare_e5x_panel66_20260919_r1}
OUT=${1:-$R/objectnav_hm3d_v2/bare_deploy_smoke_e5x_dcg_20260919}
GPU=${SMOKE_GPU:-6}
ARM=${SMOKE_ARM:-nav3r_new}
case "$GPU" in 5|6|7) ;; *) echo "smokes may use GPU 5, 6 or 7 only" >&2; exit 2;; esac
[[ "$(basename "$OUT")" == bare_*20260919* ]] || { echo "OUT must be a new bare_*20260919* dir" >&2; exit 2; }
mkdir -p "$OUT"
export PYTHONPATH="$S:$S/third_party/MTU3D"
launcher=$S/scripts/run_objectnav_v26_eval_h100.sh
prov=$PROV_DIR/deployment_provenance.json
adapter=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['adapter_checkpoint']['path'])" "$prov")
adapter_report=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['adapter_report']['path'])" "$prov")
# per-arm launcher knobs exactly as run_panel.config derives them from the arm spec (point control / shared audit / v183)
spec=$(python3 -c "import json,sys;c=json.load(open(sys.argv[1]));print(json.dumps(c['arms'][sys.argv[2]],sort_keys=True))" "$PKG/package_config.json" "$ARM")
point_control=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['point_control'])" "$spec")
shared_audit=$(python3 -c "import json,sys;print('1' if json.loads(sys.argv[1])['shared_audit'] else '0')" "$spec")
v183_on=$(python3 -c "import json,sys;print('1' if json.loads(sys.argv[1])['v183'] else '0')" "$spec")
common=(OBJECTNAV_V26_CODE_ROOT="$S"
  OBJECTNAV_V26_EVAL_SELECTION="$R/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822/train_selection2.json"
  OBJECTNAV_V26_EVAL_SPLIT=train OBJECTNAV_V26_POINT_CONTROL="$point_control" OBJECTNAV_V26_TASK_ADAPTER=
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$shared_audit" OBJECTNAV_V26_MAX_STEPS=20 OBJECTNAV_V26_CHAIN_SMOKE=1
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="$GPU" OBJECTNAV_V26_HABITAT_GPU_INDEX=0
  OBJECTNAV_V26_ADAPTER_REPORT="$adapter_report" OBJECTNAV_V182_AGGREGATE_REPORT="$PROV_DIR/v182b_three_seed_aggregate.json"
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$v183_on" OBJECTNAV_V183_MECHANISM_REPORT="$([[ "$v183_on" == 1 ]] && echo "$PROV_DIR/v182b_bare_mechanism_report.json")"
  OBJECTNAV_V182B_PIPELINE_SMOKE_ONLY=0
  NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4)
tag=${SMOKE_TAG:-r1}
echo "== provenance $prov  package $PKG  arm $ARM (point_control=$point_control shared_audit=$shared_audit v183=$v183_on)  GPU $GPU  tag $tag"
python3 - "$prov" "$PKG/package_config.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); c=json.load(open(sys.argv[2]))
assert p["exploratory"] is True and p["pipeline_smoke_only"] is False and p["decision_change_gate_mode"]=="descriptive", "expected the REAL exploratory descriptive-mode provenance"
assert c["provenance"]["file"]==sys.argv[1] and c["exploratory"] is True and not c.get("pipeline_smoke_only") and c["decision_change_gate_mode"]=="descriptive", "package/provenance mismatch"
print(json.dumps(dict(selected_seed=p["selected_seed"], selected_by=p["selected_by"], mode=p["decision_change_gate_mode"], package_role=c["role"], arms=c["arm_order"], gpus=c["allowed_gpus"], caps=c["max_point_jobs_per_gpu"])))
PY

echo "== N2. launcher guard (no GPU): exploratory env without the bare-adapter env"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=0 OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V26_EVAL_ROOT="$OUT/guard_n2_$tag" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/guard_n2_$tag.log" 2>&1
echo "guard exit=$? (expect 2): $(tail -1 "$OUT/guard_n2_$tag.log")"

echo "== N1. negative: exploratory flag OFF on the real exploratory/descriptive provenance (fail closed before navigation)"
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_EXPLORATORY=0 OBJECTNAV_V26_EVAL_ROOT="$OUT/negative_n1_$tag" \
  bash "$launcher" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/negative_n1_$tag.log" 2>&1
echo "negative exit=$? (expect nonzero)"
echo "worker refusal: $(grep -rhoE 'RuntimeError: v182b (aggregate|mechanism report|training report)[^"]*' "$OUT/negative_n1_$tag" "$OUT/negative_n1_$tag.log" 2>/dev/null | sort -u | head -2)"
echo "negative records written: $(ls "$OUT/negative_n1_$tag/rollout" 2>/dev/null | grep -c records_ || true) (expect 0)"

echo "== P1. positive: real package worker_entry, flags on, arm $ARM, 1 train episode, 20 steps, GPU $GPU"
sed 's#--worker-script "$code/scripts/mtu3d_objectnav_worker.py"#--worker-script "$NAV3R_BARE_WORKER"#' "$launcher" > "$OUT/launcher_wrapped_$tag.sh"
echo "launcher worker-script substitutions: $(grep -c 'NAV3R_BARE_WORKER' "$OUT/launcher_wrapped_$tag.sh") (expect 1)"
pos=$OUT/positive_p1_${ARM}_$tag
start=$(date +%s)
env "${common[@]}" OBJECTNAV_V182B_BARE_ADAPTER=1 OBJECTNAV_V182B_EXPLORATORY=1 OBJECTNAV_V26_EVAL_ROOT="$pos" \
  NAV3R_BARE_ARM="$ARM" NAV3R_BARE_ARM_SPEC="$spec" NAV3R_BARE_WORKER="$PKG/worker_entry.py" NAV3R_BARE_AUDIT_PATH="$pos/actual_execution_audit.jsonl" \
  bash "$OUT/launcher_wrapped_$tag.sh" nav3r_zplusm_mtu3d "$adapter" "$GPU" 0 rollout > "$OUT/positive_p1_${ARM}_$tag.log" 2>&1
rc_pos=$?; echo "positive exit=$rc_pos (expect 0) in $(( $(date +%s) - start )) s"
python3 - "$pos/rollout" "$pos/actual_execution_audit.jsonl" <<'PY'
import json,sys,glob,os
rows=[json.loads(l) for f in glob.glob(sys.argv[1]+"/records_*.jsonl") for l in open(f) if l.strip()]
audit=[json.loads(l) for l in open(sys.argv[2])] if os.path.exists(sys.argv[2]) else []
inv=("task_adapter_absent","baseline_ground_exact_native","baseline_decision_exact_native","final_ground_exact_expected_branch","frozen_versions_unchanged","no_gradient_graph")
print(json.dumps(dict(records=len(rows), audit_rows=len(audit))))
for x in rows:
    a=x["v182_runtime_acceptance"] or {}; b=x["v183_runtime_acceptance"] or {}
    trace=[d.get("details") or {} for d in x["decision_trace"]]
    print(json.dumps(dict(status=x["status"],policy=x["policy"],steps=x["steps"],decisions=x["decision_count"],adapter_kind=x["point_adapter_kind"],
        task_adapter=x["shared_task_adapter"],adapter_sha=x["point_adapter_checkpoint_sha256"][:12],
        v182_acceptance=a.get("schema"),v182_exploratory=a.get("exploratory_best_seed"),v182_confirmatory=a.get("confirmatory"),v182_selected_by=a.get("selected_by"),
        v182_median=a.get("preregistered_median_seed"),v182_seed=a.get("seed"),v182_smoke=a.get("pipeline_smoke_only"),v182_dcg_mode=a.get("decision_change_gate_mode"),
        v183_acceptance=b.get("schema"),v183_exploratory=b.get("exploratory_best_seed"),v183_confirmatory=b.get("confirmatory"),v183_smoke=b.get("pipeline_smoke_only"),
        v183_dcg_mode=b.get("decision_change_gate_mode"),v183_descriptive_not_enforced=b.get("gates_descriptive_not_enforced"),v183_hard_gate_instead=b.get("hard_gate_enforced_instead"),
        v183_deployed_decision_exact_every_record=b.get("deployed_decision_exact_baseline_every_record"),v183_dcg_value=(b.get("decision_change_gate") or {}).get("value"),
        v183_waived=b.get("gates_waived_for_exploratory"),v183_bound=b.get("bound_adapter_sha256","")[:12],v183_evidence=b.get("evidence_source"),
        v183_trace_accept=[(d.get("v183_active_class_safe_audit") or {}).get("accept_point_branch") for d in trace],
        audit_ok=all(r[k] is True for r in audit for k in inv),
        audit_exploratory=sorted({r.get("exploratory_best_seed") for r in audit}),audit_confirmatory=sorted({r.get("confirmatory") for r in audit}),
        audit_task_adapter_absent=all(r["task_adapter_absent"] for r in audit),audit_final_decision_exact_native=sorted({r["final_decision_exact_native"] for r in audit}),
        audit_point_decision_changed=[r.get("point_decision_argmax_changed") for r in audit],audit_fusion_active=[r["fusion_active"] for r in audit],
        audit_smoke=sorted({r.get("pipeline_smoke_only") for r in audit}),audit_decisions=sorted({r["decision_index"] for r in audit}))))
PY
echo "SMOKE DONE rc_positive=$rc_pos"
