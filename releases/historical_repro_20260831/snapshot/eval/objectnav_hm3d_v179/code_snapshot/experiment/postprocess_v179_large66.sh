#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
RUNTIME="$ROOT/runtime"
EXP="$RUNTIME/objectnav_hm3d_v2/v179_global_semantic_b64_large66_r2_20260822"
STAGING="$RUNTIME/staging/v179_global_semantic_b64_large_objectnav_20260822"
ORIGINAL_SELECTION="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_nav3r_ggf_v16_20260815/selection.json"
AUDITOR="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_nav3r_ggf_v16_20260815/code_snapshot/audit_mtu3d_objectnav_ggf.py"
DRIVER="$RUNTIME/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
ANALYSIS_PY="$RUNTIME/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
EXPECTED_SELECTION_FILE_SHA256=3b83f0df74191430b0377a139868101ef685ce4b034e919e0f6ab34281a59515
EXPECTED_ANALYZER_SHA256=a87e6ead829a92f93e193d47fedcad5e6ae58407f3a8269612dd55854b16f553
EXPECTED_AUDITOR_SHA256=ef03171e8765f89b422d48ed64c3c4c14a3f8113081b1185125c44cbf866f97a
AUDIT_SELECTION="$EXP/controller/selection_v6_audit_projection.json"
POSTPROCESS_AMENDMENT="$EXP/controller/postprocess_amendment_r1.json"

test -d "$EXP"
test "$(sha256sum "$EXP/selection.json" | awk '{print $1}')" = "$EXPECTED_SELECTION_FILE_SHA256"
test "$(sha256sum "$STAGING/analyze_v179_large66.py" | awk '{print $1}')" = "$EXPECTED_ANALYZER_SHA256"
test "$(sha256sum "$AUDITOR" | awk '{print $1}')" = "$EXPECTED_AUDITOR_SHA256"

# The immutable v16 auditor predates the v179 selection schema and accepts only
# its v5/v6 labels.  Build a deterministic compatibility projection after
# validating every selection invariant that the auditor relies on.  The source
# selection remains immutable and is still used by the metric analyzer.
"$ANALYSIS_PY" - \
  "$EXP/selection.json" \
  "$AUDIT_SELECTION" \
  "$POSTPROCESS_AMENDMENT" \
  "$STAGING/postprocess_v179_large66.sh" <<'PY'
import copy
import hashlib
import json
import pathlib
import sys

source_path = pathlib.Path(sys.argv[1])
projection_path = pathlib.Path(sys.argv[2])
amendment_path = pathlib.Path(sys.argv[3])
postprocess_path = pathlib.Path(sys.argv[4])

expected_source_sha256 = "3b83f0df74191430b0377a139868101ef685ce4b034e919e0f6ab34281a59515"
expected_source_schema = "nav3r-hm3d-objectnav-selection/v179-v16-compatible"
projected_schema = "nav3r-hm3d-objectnav-selection/v6-heldout-model"
expected_auditor_sha256 = "ef03171e8765f89b422d48ed64c3c4c14a3f8113081b1185125c44cbf866f97a"

source_bytes = source_path.read_bytes()
source_sha256 = hashlib.sha256(source_bytes).hexdigest()
if source_sha256 != expected_source_sha256:
    raise RuntimeError(f"selection SHA mismatch: {source_sha256}")
source = json.loads(source_bytes)
checks = {
    "source_schema": source.get("schema") == expected_source_schema,
    "no_goal_coordinates_for_policy": source.get("uses_goal_coordinates_for_policy") is False,
    "all_official_goal_viewpoints": source.get("evaluation_uses_all_official_goal_viewpoints") is True,
    "development_scene_overlap_zero": source.get("development_scene_overlap_count") == 0,
    "model_scene_overlap_zero": source.get("model_scene_overlap_count") == 0,
    "episode_count_66": len(source.get("episodes", [])) == 66,
    "declared_episode_count_66": source.get("episode_count") == 66,
    "unique_episode_identities": len({row.get("identity_sha256") for row in source.get("episodes", [])}) == 66,
}
failed = [name for name, passed in checks.items() if not passed]
if failed:
    raise RuntimeError(f"selection compatibility projection rejected: {failed}")

projection = copy.deepcopy(source)
projection["schema"] = projected_schema
changed_fields = sorted(
    key for key in set(source) | set(projection)
    if source.get(key) != projection.get(key)
)
if changed_fields != ["schema"]:
    raise RuntimeError(f"unexpected projection changes: {changed_fields}")
projection_path.parent.mkdir(parents=True, exist_ok=True)
projection_text = json.dumps(projection, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
projection_path.write_text(projection_text, encoding="utf-8")
projection_sha256 = hashlib.sha256(projection_text.encode("utf-8")).hexdigest()

amendment = {
    "schema": "nav3r-v179-postprocess-amendment/v1",
    "classification": "audit_schema_compatibility_only",
    "reason": "immutable v16 auditor accepts only v5/v6 selection schema labels",
    "source_selection_path": str(source_path),
    "source_selection_sha256": source_sha256,
    "source_selection_schema": expected_source_schema,
    "source_selection_immutable": True,
    "audit_projection_path": str(projection_path),
    "audit_projection_sha256": projection_sha256,
    "audit_projection_schema": projected_schema,
    "audit_projection_changed_fields": changed_fields,
    "selection_invariant_checks": checks,
    "metric_analyzer_uses_original_selection": True,
    "model_data_records_metrics_thresholds_changed": False,
    "auditor_sha256": expected_auditor_sha256,
    "postprocess_before_amendment_sha256": "36c3e9257f0cc24e079dc2fdc8c1637f17a04e6c60bf83c70f599e2dbce72d90",
    "postprocess_after_amendment_sha256": hashlib.sha256(postprocess_path.read_bytes()).hexdigest(),
}
amendment_path.write_text(
    json.dumps(amendment, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps({
    "status": "pass",
    "source_sha256": source_sha256,
    "projection_sha256": projection_sha256,
    "changed_fields": changed_fields,
}, sort_keys=True))
PY

if [[ -s "$EXP/controller/started.tsv" ]]; then
  while IFS=$'\t' read -r pid _rest; do
    if kill -0 "$pid" 2>/dev/null; then
      printf 'refusing postprocess while shard PID %s is alive\n' "$pid" >&2
      exit 2
    fi
  done < "$EXP/controller/started.tsv"
fi

for group in baseline nav_seed42 nav_seed123 nav_seed777; do
  count="$(find "$EXP/$group" -maxdepth 1 -type f -name 'records_*.jsonl' -print0 \
    | xargs -0 -r cat | wc -l)"
  if [[ "$count" -ne 66 ]]; then
    printf '%s: expected 66 records, got %s\n' "$group" "$count" >&2
    exit 3
  fi
done

indices="$(seq -s, 0 65)"
"$DRIVER" "$AUDITOR" \
  --output-root "$EXP/baseline" \
  --selection "$AUDIT_SELECTION" \
  --policy mtu3d_baseline \
  --indices "$indices" \
  --audit-json "$EXP/baseline/audit_v179.json"
for seed in 42 123 777; do
  "$DRIVER" "$AUDITOR" \
    --output-root "$EXP/nav_seed${seed}" \
    --selection "$AUDIT_SELECTION" \
    --policy nav3r_zplusm_mtu3d \
    --indices "$indices" \
    --audit-json "$EXP/nav_seed${seed}/audit_v179.json"
done

"$ANALYSIS_PY" "$STAGING/analyze_v179_large66.py" \
  --experiment-root "$EXP" \
  --original-selection "$ORIGINAL_SELECTION" \
  --bootstrap-samples 100000 \
  --bootstrap-seed 20260822

sha256sum \
  "$EXP/selection.json" \
  "$AUDIT_SELECTION" \
  "$POSTPROCESS_AMENDMENT" \
  "$EXP/preregistration.json" \
  "$EXP/baseline/audit_v179.json" \
  "$EXP/nav_seed42/audit_v179.json" \
  "$EXP/nav_seed123/audit_v179.json" \
  "$EXP/nav_seed777/audit_v179.json" \
  "$EXP/v179_large66_analysis.json" \
  "$EXP/v179_large66_episodes.csv" \
  "$STAGING/analyze_v179_large66.py" \
  "$STAGING/prepare_large_selection.py" \
  "$STAGING/start_v179_large66.sh" \
  "$STAGING/postprocess_v179_large66.sh" \
  > "$EXP/controller/postprocess_SHA256SUMS.txt"
date -Is > "$EXP/controller/postprocessed_at.txt"
printf 'v179 postprocess complete: %s\n' "$EXP/v179_large66_analysis.json"
