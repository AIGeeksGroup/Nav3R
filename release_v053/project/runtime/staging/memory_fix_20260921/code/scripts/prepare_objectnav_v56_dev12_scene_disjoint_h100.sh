#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817"
selection="$panel/selection.json"
legacy_formal="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
history="$panel/historical_val_identity_exclusion_v64.json"
formal="$panel/fresh_episode_formal360_v64.json"

test -s "$legacy_formal"
mkdir -p "$panel"
export CUDA_VISIBLE_DEVICES="${OBJECTNAV_V56_SELECTION_GPU:-3}"
export PYTHONPATH="$code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

if [[ ! -s "$selection" ]]; then
  "$python" "$code/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$code" \
    --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$runtime/habitat/data/scene_datasets/hm3d" \
    --split val --selection "$selection" --selection-only \
    --episode-count 12 --maximum-episodes-per-scene 1 \
    --selection-seed 20260817 --selection-candidates-per-category 500 \
    --exclude-selection "$legacy_formal" \
    --gpu-index 0 --maximum-navmesh-snap-m inf \
    --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 \
    --output-root "$panel/selection_runtime" \
    >"$panel/selection_build.log" 2>&1
fi

if [[ ! -s "$history" ]]; then
  "$python" "$code/scripts/build_objectnav_historical_identity_exclusion_v64.py" \
    --record-root "$runtime/objectnav_hm3d_v2" \
    --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --split val --output "$history"
fi

if [[ ! -s "$formal" ]]; then
  "$python" "$code/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$code" \
    --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$runtime/habitat/data/scene_datasets/hm3d" \
    --split val --selection "$formal" --selection-only \
    --episode-count 360 --maximum-episodes-per-scene 16 \
    --selection-seed 20260817 --selection-candidates-per-category 1000 \
    --exclude-selection "$selection" \
    --exclude-identity-selection "$history" \
    --gpu-index 0 --maximum-navmesh-snap-m inf \
    --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 \
    --output-root "$panel/formal_selection_runtime" \
    >"$panel/formal_selection_build.log" 2>&1
fi

"$python" - "$selection" "$formal" "$history" "$panel/partition_audit.json" <<'PY'
import hashlib, json, pathlib, sys

development_path, formal_path, history_path, output_path = map(pathlib.Path, sys.argv[1:])
development = json.load(open(development_path, encoding="utf-8"))
formal = json.load(open(formal_path, encoding="utf-8"))
history = json.load(open(history_path, encoding="utf-8"))
dev_rows = development["episodes"]
formal_rows = formal["episodes"]
history_rows = history["episodes"]
dev_scenes = {str(row["scene_id"]) for row in dev_rows}
formal_scenes = {str(row["scene_id"]) for row in formal_rows}
dev_ids = {str(row["identity_sha256"]) for row in dev_rows}
formal_ids = {str(row["identity_sha256"]) for row in formal_rows}
history_ids = {str(row["identity_sha256"]) for row in history_rows}
if len(dev_rows) != 12 or len(dev_scenes) != 12:
    raise SystemExit("development panel is not exactly 12 episodes from 12 scenes")
if development.get("category_counts") != {
    "bed": 2, "chair": 2, "plant": 2,
    "sofa": 2, "toilet": 2, "tv_monitor": 2,
}:
    raise SystemExit("development panel is not category-balanced")
if dev_scenes & formal_scenes or dev_ids & formal_ids:
    raise SystemExit("development and final ObjectNav panels overlap")
if len(formal_rows) != 360 or len(formal_scenes) != 24:
    raise SystemExit("fresh-episode final ObjectNav panel identity drift")
if formal.get("category_counts") != {
    "bed": 60, "chair": 60, "plant": 60,
    "sofa": 60, "toilet": 60, "tv_monitor": 60,
}:
    raise SystemExit("fresh-episode final panel is not category-balanced")
scene_counts = list(formal.get("scene_episode_counts", {}).values())
if (
    len(scene_counts) != 24
    or max(scene_counts) > 16
    or min(scene_counts) < 11
):
    raise SystemExit("fresh-episode final panel scene allocation drift")
if formal_ids & history_ids:
    raise SystemExit("fresh formal panel contains a historically rolled episode")
if history.get("all_official_validation_scenes_historically_touched") is not True:
    raise SystemExit("historical scene-exposure disclosure drift")
if development.get("uses_goal_coordinates_for_policy") is not False:
    raise SystemExit("development selection policy leak metadata drift")
if formal.get("uses_goal_coordinates_for_policy") is not False:
    raise SystemExit("formal selection policy leak metadata drift")

def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

report = {
    "schema": "nav3r-objectnav-v56-development-final-partition/v1",
    "status": "pass",
    "development_selection": str(development_path.resolve()),
    "development_selection_file_sha256": sha(development_path),
    "development_selection_sha256": development["selection_sha256"],
    "development_episode_count": len(dev_rows),
    "development_scene_count": len(dev_scenes),
    "development_scenes": sorted(dev_scenes),
    "development_categories": development["category_counts"],
    "formal_selection": str(formal_path.resolve()),
    "formal_selection_file_sha256": sha(formal_path),
    "formal_selection_sha256": formal["selection_sha256"],
    "formal_episode_count": len(formal_rows),
    "formal_scene_count": len(formal_scenes),
    "formal_scenes": sorted(formal_scenes),
    "scene_overlap_count": 0,
    "episode_identity_overlap_count": 0,
    "historical_identity_exclusion_manifest": str(history_path.resolve()),
    "historical_identity_exclusion_manifest_sha256": sha(history_path),
    "historically_touched_identity_count": len(history_ids),
    "formal_historical_identity_overlap_count": 0,
    "all_public_val_scenes_historically_touched": True,
    "formal_is_scene_pristine_across_the_full_research_history": False,
    "formal_is_exact_episode_pristine_across_the_full_research_history": True,
    "formal_is_scene_disjoint_from_current_v56_development": True,
    "formal_is_scene_disjoint_from_official_train": True,
    "claim_scope": (
        "official-train-scene-disjoint_current-development-scene-disjoint_"
        "historically-unseen-episode_evaluation; not hidden-test evidence"
    ),
    "formal_results_used_to_select_development_episodes": False,
    "formal_selection_uses_navigation_metrics": False,
    "hidden_habitat_test_submission_required_for_scene_pristine_claim": True,
}
output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
PY

"$python" "$code/scripts/audit_objectnav_runtime_chain.py" \
  --selection "$selection" \
  --scene-root "$runtime/habitat/data/scene_datasets/hm3d" \
  --gpu-index 0 --output "$panel/runtime_chain_audit.json"

printf 'ObjectNav v56 scene-disjoint 12-scene development panel: PASS\n'
