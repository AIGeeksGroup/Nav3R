#!/usr/bin/env bash
# E4 (bare_frame program): pipeline smoke of the one-shot offline gate evaluator on GPU 5.
#
# Runs, in order: (1) the evaluator --dry-run (CPU), (2) the preregistration writer, (3) the GPU
# evaluation of a v182 source+gate pair against a bare-policy capture, with the preregistration
# verified, (4) integrity asserts on the output.
#
# Historical seed123 smoke (adapters trained in the v132 frame; numbers meaningless, output marked
# pipeline_smoke_only) -- the ONLY documented use of E4_SMOKE_ALLOW_V132_FRAME=1:
#   E4_SMOKE_ALLOW_V132_FRAME=1 E4_OUT=$runtime/ptv3/bare_e4_offline_gate_smoke_r3_20260918 \
#     bash launch_e4_offline_gate_smoke_h100.sh
# Bare-frame (v182b) checkpoints: leave E4_SMOKE_ALLOW_V132_FRAME unset (default 0) and pass
# E4_SOURCE/E4_GATE; the evaluator then requires the scene list to be clean confirmation scenes
# of those checkpoints (or set E4_EXPLORATORY=1 for a non-citable exploratory run).
#
# Environment knobs (all optional):
#   E4_OUT        output directory (created; must not contain e4_smoke_<tag>.* or preregistration_smoke.json)
#   E4_TAG        output tag (default seed123)
#   E4_SOURCE     best_source_v182*.pt (default: historical seed123; requires E4_SMOKE_ALLOW_V132_FRAME=1)
#   E4_GATE       best_adapter_v182*.pt (default: historical seed123; requires E4_SMOKE_ALLOW_V132_FRAME=1)
#   E4_CAPTURE    bare capture root containing decision_caches/ and the merged label file
#   E4_LABEL      merged teacher label jsonl (default $E4_CAPTURE/teacher_labels_complete2.jsonl)
#   E4_SCENES     scene list json (default: written from the label file's scenes into $E4_OUT)
#   E4_GPU        physical GPU id (default 5; only 5 is allowed for smokes)
#   E4_SMOKE_ALLOW_V132_FRAME  1 = pass --allow-v132-frame-checkpoint-for-pipeline-smoke (default 0)
#   E4_EXPLORATORY             1 = pass --exploratory-unpreregistered --allow-scene-overlap-for-exploration (default 0)
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
stage="$runtime/staging/bare_frame_20260918/code"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
out="${E4_OUT:-$runtime/ptv3/bare_e4_offline_gate_smoke_20260918}"
tag="${E4_TAG:-seed123}"
default_source="$runtime/ptv3/objectnav_v182_layer34_source_formal_r2_seed123_20260823/best_source_v182.pt"
default_gate="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"
source_ckpt="${E4_SOURCE:-$default_source}"
gate_ckpt="${E4_GATE:-$default_gate}"
capture="${E4_CAPTURE:-$runtime/objectnav_hm3d_v2/bare_onpolicy_capture_smoke_r1_20260918}"
label="${E4_LABEL:-$capture/teacher_labels_complete2.jsonl}"
gpu="${E4_GPU:-5}"
allow_v132="${E4_SMOKE_ALLOW_V132_FRAME:-0}"
exploratory="${E4_EXPLORATORY:-0}"

[[ "$gpu" == "5" ]] || { echo "smokes may use GPU 5 only" >&2; exit 2; }
[[ "$out" == *bare_*20260918* ]] || { echo "output dir must be a new bare_*20260918* directory" >&2; exit 2; }
if [[ "$source_ckpt" == "$default_source" || "$gate_ckpt" == "$default_gate" ]] && [[ "$allow_v132" != "1" ]]; then
  echo "the default seed123 checkpoints were trained in the historical v132 frame; set E4_SMOKE_ALLOW_V132_FRAME=1 explicitly for that pipeline smoke, or pass bare E4_SOURCE/E4_GATE" >&2
  exit 2
fi
for file in "$source_ckpt" "$gate_ckpt" "$label" "$stage/scripts/evaluate_v182b_offline_gate.py" "$stage/scripts/preregister_v182b_offline_gate.py"; do test -s "$file"; done
test -d "$capture/decision_caches"
mkdir -p "$out"
for f in "$out/e4_smoke_${tag}.json" "$out/e4_smoke_${tag}.md" "$out/e4_smoke_${tag}.records.jsonl" \
         "$out/e4_smoke_${tag}.dry_run.json" "$out/e4_smoke_${tag}.log" "$out/preregistration_smoke.json"; do
  if [[ -e "$f" ]]; then echo "refusing to overwrite $f (use a new E4_OUT or E4_TAG)" >&2; exit 2; fi
done
scenes="${E4_SCENES:-$out/smoke_scenes.json}"
if [[ ! -s "$scenes" ]]; then
  "$python" - "$label" "$scenes" <<'PY'
import json, pathlib, sys
label, target = map(pathlib.Path, sys.argv[1:3])
scenes = sorted({json.loads(line)["scene_id"] for line in label.read_text(encoding="utf-8").splitlines() if line.strip()})
with target.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(scenes) + "\n")
print(json.dumps({"scenes": scenes}))
PY
fi

export PYTHONPATH="$stage:$stage/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8
extra=()
prereg_extra=()
if [[ "$allow_v132" == "1" ]]; then
  extra+=(--allow-v132-frame-checkpoint-for-pipeline-smoke)
  prereg_extra+=(--skip-scene-split-precheck)
fi
if [[ "$exploratory" == "1" ]]; then
  extra+=(--exploratory-unpreregistered --allow-scene-overlap-for-exploration)
  prereg_extra+=(--skip-scene-split-precheck)
fi
common=(
  --project-root "$stage" --mtu3d-root "$stage/third_party/MTU3D"
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"
  --stage2-checkpoint-profile ovon --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth"
  --source-checkpoint "$source_ckpt" --gate-checkpoint "$gate_ckpt"
  --label "$label" --cache-root "$capture/decision_caches" --scenes "$scenes"
  --minimum-decision-index 4 --maximum-decisions-per-scene 0 --bootstrap-replicates 100000 --seed 20260918
)

CUDA_VISIBLE_DEVICES= "$python" "$stage/scripts/preregister_v182b_offline_gate.py" \
  --project-root "$stage" --label "$label" --cache-root "$capture/decision_caches" --scenes "$scenes" \
  --minimum-decision-index 4 --maximum-decisions-per-scene 0 --bootstrap-replicates 100000 --seed 20260918 \
  --seed-checkpoint "${tag}=${source_ckpt},${gate_ckpt}" --experiment-id E4-smoke "${prereg_extra[@]}" \
  --note "pipeline smoke; v132-frame adapters allowed=$allow_v132; exploratory=$exploratory" \
  --output "$out/preregistration_smoke.json"

CUDA_VISIBLE_DEVICES= "$python" "$stage/scripts/evaluate_v182b_offline_gate.py" --dry-run "${common[@]}" \
  --preregistration "$out/preregistration_smoke.json" \
  --output "$out/e4_smoke_${tag}.json" "${extra[@]}" >"$out/e4_smoke_${tag}.dry_run.json"
echo "dry-run: OK ($out/e4_smoke_${tag}.dry_run.json)"

CUDA_VISIBLE_DEVICES="$gpu" "$python" "$stage/scripts/evaluate_v182b_offline_gate.py" "${common[@]}" \
  --preregistration "$out/preregistration_smoke.json" --verify-cache-sha256 --device cuda:0 \
  --output "$out/e4_smoke_${tag}.json" "${extra[@]}" >"$out/e4_smoke_${tag}.log" 2>&1
echo "evaluation: OK ($out/e4_smoke_${tag}.json)"
"$python" - "$out/e4_smoke_${tag}.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
checks = d["subsets"]["all"]["checks"]
assert d["integrity"]["frozen_mtu3d_state_unchanged"] is True
assert d["integrity"]["adapter_state_unchanged"] is True
assert d["preregistration"]["verified"] is True
assert checks["fresh_baseline_exact_cached_rate"] == 1.0
assert checks["ptv3_zero_exact_baseline_rate"] == 1.0
assert checks["zero_gate_public_exact_baseline_rate"] == 1.0
assert checks["deployed_decision_logits_exact_baseline_rate"] == 1.0
print(json.dumps({"role": d["role"], "confirmatory": d["confirmatory"], "rows": d["data"]["counts"]["rows"], "checks": checks,
                  "scene_split": {"passed": d["scene_split"]["passed"], "enforced": d["scene_split"]["enforced"], "violations": d["scene_split"]["violations"]},
                  "verdict_all_decidable_passed": d["verdict"]["all_decidable_passed"]}, indent=2))
PY
printf 'E4 offline gate smoke (%s): COMPLETE\n' "$tag"
