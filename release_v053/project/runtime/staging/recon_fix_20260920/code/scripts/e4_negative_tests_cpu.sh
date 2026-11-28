#!/usr/bin/env bash
# CPU-only negative/positive tests of the fixed E4 evaluator (dry-run + preregistration + aggregate refusals).
set -u
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R="$root/runtime"; S="$R/staging/bare_frame_20260918/code"
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
OUT="${E4_OUT:-$R/ptv3/bare_e4_offline_gate_smoke_r3_20260918}"; NEG="$OUT/negative_tests"
mkdir -p "$NEG"
export PYTHONPATH="$S:$S/third_party/MTU3D" MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=
CAP="$R/objectnav_hm3d_v2/bare_onpolicy_capture_smoke_r1_20260918"
LABEL="$CAP/teacher_labels_complete2.jsonl"
E3="$R/ptv3/bare_v182b_smoke_r1_20260918"
OLD_SRC="$R/ptv3/objectnav_v182_layer34_source_formal_r2_seed123_20260823/best_source_v182.pt"
OLD_GATE="$R/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"
common=(--project-root "$S" --mtu3d-root "$S/third_party/MTU3D" --label "$LABEL" --cache-root "$CAP/decision_caches"
        --minimum-decision-index 4 --bootstrap-replicates 100000 --seed 20260918 --dry-run)
run() { # name expected_rc args...
  local name="$1" expect="$2"; shift 2
  "$PY" "$S/scripts/evaluate_v182b_offline_gate.py" "$@" >"$NEG/$name.out" 2>"$NEG/$name.err"; local rc=$?
  local last; last=$(grep -E "Error|error:" "$NEG/$name.err" | tail -1 | cut -c1-330)
  if [[ "$rc" == "$expect" ]]; then echo "PASS [$name] rc=$rc  $last"; else echo "FAIL [$name] rc=$rc expected $expect  $last"; fi
}
echo "== T1 confirmatory role (bare E3 gate) without --preregistration -> refused"
run t1_confirmatory_needs_prereg 1 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t1.json"
echo "== T2 exploratory on E3 gate, scene fRZhp6vWGw7 (its TRAINING scene; confirmation_scenes=[]) -> scene split refused"
run t2_exploratory_scene_split 1 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t2.json" --exploratory-unpreregistered
echo "== T3 exploratory + --allow-scene-overlap-for-exploration -> accepted, recorded"
run t3_exploratory_overlap_allowed 0 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t3.json" --exploratory-unpreregistered --allow-scene-overlap-for-exploration
"$PY" - "$NEG/t3_exploratory_overlap_allowed.out" <<'PY'
import json,sys; d=json.load(open(sys.argv[1]))
print("   role", d["evaluation_role"], "confirmatory", d["confirmatory"], "frame", d["checkpoints"]["frame"], "gate frame_evidence", json.dumps(d["checkpoints"]["gate_checkpoint"]["frame_evidence"]))
print("   scene_split passed", d["scene_split"]["passed"], "enforced", d["scene_split"]["enforced"]); [print("     -", v) for v in d["scene_split"]["violations"]]
print("   training_report", d["checkpoints"]["gate_checkpoint"]["training_report"]["path"], d["checkpoints"]["gate_checkpoint"]["training_report"]["matched_by"])
PY
echo "== T4 --allow-scene-overlap-for-exploration without --exploratory-unpreregistered -> argparse error"
run t4_overlap_flag_requires_exploratory 2 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t4.json" --allow-scene-overlap-for-exploration
echo "== T5 v132-frame seed123 gate without the smoke flag -> refused"
run t5_v132_refused 1 "${common[@]}" --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" --scenes fRZhp6vWGw7 --output "$NEG/t5.json"
echo "== T6 confirmatory flags forbidden: --skip-fresh-baseline-check with preregistration on E3 gate -> refused"
run t6_skip_flags_forbidden 1 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t6.json" --preregistration "$NEG/nonexistent.json" --skip-fresh-baseline-check
echo "== T7 preregistration precheck: E3 gate as seed with scene fRZhp6vWGw7 -> precheck refuses"
"$PY" "$S/scripts/preregister_v182b_offline_gate.py" --project-root "$S" --label "$LABEL" --cache-root "$CAP/decision_caches" --scenes fRZhp6vWGw7 --seed-checkpoint "e3=$E3/source/best_source_v182b.pt,$E3/gate/best_adapter_v182b.pt" --output "$NEG/t7_prereg.json" >"$NEG/t7.out" 2>"$NEG/t7.err"; rc=$?
echo "   rc=$rc (expect 1): $(grep -E 'Error' "$NEG/t7.err" | tail -1 | cut -c1-400)"; test ! -e "$NEG/t7_prereg.json" && echo "   no file written: OK"
echo "== T8 preregistration with --skip-scene-split-precheck (recorded) then evaluator verification with a DIFFERENT row cap / cache root -> refused"
"$PY" "$S/scripts/preregister_v182b_offline_gate.py" --project-root "$S" --label "$LABEL" --cache-root "$CAP/decision_caches" --scenes fRZhp6vWGw7 --maximum-decisions-per-scene 0 --seed-checkpoint "e3=$E3/source/best_source_v182b.pt,$E3/gate/best_adapter_v182b.pt" --skip-scene-split-precheck --output "$NEG/t8_prereg.json" >"$NEG/t8_prereg.out" 2>&1; echo "   prereg rc=$? $(tail -c 300 "$NEG/t8_prereg.out" | tr -d '\n' | cut -c1-200)"
run t8a_rowcap_mismatch 1 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t8a.json" --exploratory-unpreregistered --allow-scene-overlap-for-exploration --preregistration "$NEG/t8_prereg.json" --maximum-decisions-per-scene 96
run t8b_cacheroot_mismatch 1 --project-root "$S" --mtu3d-root "$S/third_party/MTU3D" --label "$LABEL" --cache-root "$CAP" --minimum-decision-index 4 --bootstrap-replicates 100000 --seed 20260918 --dry-run --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t8b.json" --exploratory-unpreregistered --allow-scene-overlap-for-exploration --preregistration "$NEG/t8_prereg.json"
echo "== T8c same preregistration, matching parameters, exploratory -> verified"
run t8c_prereg_verified 0 "${common[@]}" --gate-checkpoint "$E3/gate/best_adapter_v182b.pt" --scenes fRZhp6vWGw7 --output "$NEG/t8c.json" --exploratory-unpreregistered --allow-scene-overlap-for-exploration --preregistration "$NEG/t8_prereg.json"
"$PY" - "$NEG/t8c_prereg_verified.out" <<'PY'
import json,sys; d=json.load(open(sys.argv[1])); p=d["preregistration"]
print("   verified", p["verified"], "matched_seed", p["matched_seed"], "checks", json.dumps(p["checks"]))
PY
echo "== T8d evaluated checkpoint NOT in preregistered seed set (seed123 v132 gate vs prereg pinning e3) -> refused"
run t8d_not_preregistered_seed 1 "${common[@]}" --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" --scenes fRZhp6vWGw7 --output "$NEG/t8d.json" --allow-v132-frame-checkpoint-for-pipeline-smoke --preregistration "$NEG/t8_prereg.json"
echo "== T9 old schema-v1 preregistration (r2 smoke) -> schema mismatch refused"
run t9_old_prereg_schema 1 "${common[@]}" --source-checkpoint "$OLD_SRC" --gate-checkpoint "$OLD_GATE" --scenes "$R/ptv3/bare_e4_offline_gate_smoke_r2_20260918/smoke_scenes.json" --output "$NEG/t9.json" --allow-v132-frame-checkpoint-for-pipeline-smoke --preregistration "$R/ptv3/bare_e4_offline_gate_smoke_r2_20260918/preregistration_smoke.json"
echo "== T10 aggregate refusals on the r2 (schema v1) smoke output"
run t10a_aggregate_old_schema 1 --aggregate-seed-outputs "$R/ptv3/bare_e4_offline_gate_smoke_r2_20260918/e4_smoke_seed123.json" --output "$NEG/t10a_agg.json"
echo "== T11 --help mentions every new flag"
"$PY" "$S/scripts/evaluate_v182b_offline_gate.py" --help > "$NEG/help.txt"; for f in --training-report --exploratory-unpreregistered --allow-scene-overlap-for-exploration --allow-smoke-outputs --preregistration --skip-fresh-baseline-check --maximum-decisions-per-scene; do grep -q -- "$f" "$NEG/help.txt" && echo "   help has $f" || echo "   MISSING $f"; done
"$PY" "$S/scripts/preregister_v182b_offline_gate.py" --help > "$NEG/help_prereg.txt"; for f in --maximum-decisions-per-scene --skip-scene-split-precheck --training-report --seed-checkpoint; do grep -q -- "$f" "$NEG/help_prereg.txt" && echo "   prereg help has $f" || echo "   MISSING $f"; done
