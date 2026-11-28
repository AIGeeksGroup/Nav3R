#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
oof_ranker="$runtime/ptv3/objectnav_v50_candidate_token_ranker_oof5_three_seed_20260817/oof_three_seed_report.json"
oof_bridge="$runtime/ptv3/objectnav_v53_mtu3d_ranker_bridge_oof5_three_seed_20260817/oof_three_seed_report.json"
ranker_root="${OBJECTNAV_V54_RANKER_ROOT:-$runtime/ptv3/objectnav_v54_candidate_token_ranker_deploy_three_seed_20260817}"
bridge_root="${OBJECTNAV_V55_BRIDGE_ROOT:-$runtime/ptv3/objectnav_v55_mtu3d_ranker_bridge_deploy_three_seed_20260817}"
seeds=(42 123 777)
gpus=(3 4 5)

"$python" - "$oof_ranker" "$oof_bridge" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"deploy training prerequisite did not pass: {path}")
PY

mkdir -p "$ranker_root" "$bridge_root"
pids=()
for slot in "${!seeds[@]}"; do
  seed="${seeds[$slot]}"
  gpu="${gpus[$slot]}"
  output="$ranker_root/seed${seed}/fold0"
  mkdir -p "$output"
  OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
  OBJECTNAV_V43_RANKER_OUTPUT="$output" \
  OBJECTNAV_V43_RANKER_STEPS=3000 \
  OBJECTNAV_V43_RANKER_SELECTION_INTERVAL=250 \
  OBJECTNAV_V43_RANKER_MAX_DECISIONS_PER_SCENE=50 \
  OBJECTNAV_V43_RANKER_FOLD_COUNT=1 \
  OBJECTNAV_V43_RANKER_FOLD_INDEX=0 \
  OBJECTNAV_V43_RANKER_SELECTION_SCENE_COUNT=29 \
    bash "$code/scripts/run_train_ptv3_candidate_token_ranker_v43_h100.sh" \
      "$seed" "$gpu" >"$output/train.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

ranker_reports=()
for seed in "${seeds[@]}"; do
  ranker_reports+=("$ranker_root/seed${seed}/fold0/training_report.json")
done
"$python" - "${ranker_reports[@]}" <<'PY'
import json, sys
for path in sys.argv[1:]:
    report = json.load(open(path, encoding="utf-8"))
    split = report.get("split_protocol") or {}
    if report.get("status") != "complete":
        raise SystemExit(f"deploy ranker did not complete: {path}")
    if not report["best_selection"]["strict_information_gate"]["passed"]:
        raise SystemExit(f"deploy ranker failed its scene-disjoint causal gate: {path}")
    if split.get("fold_count") != 1 or split.get("external_split") is not None:
        raise SystemExit(f"deploy ranker split drift: {path}")
PY

pids=()
for slot in "${!seeds[@]}"; do
  seed="${seeds[$slot]}"
  gpu="${gpus[$slot]}"
  output="$bridge_root/seed${seed}"
  mkdir -p "$output"
  OBJECTNAV_V44_CAPTURE_ROOT="$capture" \
  OBJECTNAV_V44_RANKER_ROOT="$ranker_root" \
  OBJECTNAV_V44_OUTPUT="$output" \
  OBJECTNAV_V44_STEPS=2000 \
  OBJECTNAV_V44_SELECTION_INTERVAL=250 \
  OBJECTNAV_V44_MAX_DECISIONS_PER_SCENE=5 \
  OBJECTNAV_V44_FOLD_COUNT=1 \
  OBJECTNAV_V44_SELECTION_SCENE_COUNT=29 \
    bash "$code/scripts/run_train_mtu3d_ptv3_ranker_fusion_v44_h100.sh" \
      "$seed" "$gpu" 0 >"$output/train.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done

bridge_reports=()
for seed in "${seeds[@]}"; do
  bridge_reports+=("$bridge_root/seed${seed}/training_report.json")
done
"$python" - "$ranker_root" "$bridge_root" "${bridge_reports[@]}" <<'PY'
import hashlib, json, pathlib, sys

ranker_root = pathlib.Path(sys.argv[1]).resolve()
bridge_root = pathlib.Path(sys.argv[2]).resolve()
reports = [pathlib.Path(value).resolve() for value in sys.argv[3:]]

def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

models = {}
for report_path in reports:
    report = json.load(open(report_path, encoding="utf-8"))
    if report.get("status") != "pass":
        raise SystemExit(f"deploy bridge failed: {report_path}")
    if not report["overall_gates"]["causal_bridge_gate_passed"]:
        raise SystemExit(f"deploy bridge causal gate failed: {report_path}")
    if not report["overall_gates"]["frozen_integrity_passed"]:
        raise SystemExit(f"deploy bridge frozen integrity failed: {report_path}")
    seed = str(report["seed"])
    adapter = pathlib.Path(report["adapter_checkpoint"]).resolve()
    ranker = ranker_root / f"seed{seed}" / "fold0" / "best_point_ranker.pt"
    models[seed] = {
        "adapter": str(adapter.resolve()),
        "adapter_sha256": sha(adapter),
        "ranker": str(ranker.resolve()),
        "ranker_sha256": sha(ranker),
        "training_report": str(report_path),
        "training_report_sha256": sha(report_path),
    }
manifest = {
    "schema": "nav3r-objectnav-v55-deploy-manifest/v1",
    "status": "pass",
    "official_hm3d_train_only": True,
    "formal_hm3d_validation_touched": False,
    "seeds": [42, 123, 777],
    "frozen_mtu3d_ptv3_ranker": True,
    "trainable_component": "rank32_bridge_and_scalar_gate_only",
    "models": models,
}
path = bridge_root / "deploy_manifest.json"
path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"status": "pass", "manifest": str(path)}))
PY

printf 'ObjectNav v54/v55 deployable three-seed checkpoints: PASS\n'
