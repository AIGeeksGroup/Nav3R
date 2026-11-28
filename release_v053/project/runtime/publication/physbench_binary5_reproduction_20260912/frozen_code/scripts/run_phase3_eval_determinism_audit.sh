#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

WEIGHTS="experiments/phase3_train_20260721/phase3_evalnorm_stage2_cov050_early250_seed42_n250/model.safetensors"
ROOT="experiments/recon_phase3_20260721"

if [[ "${PHASE3_AUDIT_COMPARE_ONLY:-false}" != "true" ]]; then
  for repeat in 1 2; do
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt \
      --kf_every 1 \
      --max_views 8 \
      --prior_source mvsplat \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      --no-mvsplat_adaptive_depth \
      --weights "${WEIGHTS}" \
      --output_dir "${ROOT}/determinism_repeat${repeat}" \
      --no_save_artifacts
  done
fi

.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path("experiments/recon_phase3_20260721")
paths = [root / f"determinism_repeat{i}/HM3D/metrics.json" for i in (1, 2)]
payloads = [json.loads(path.read_text()) for path in paths]
keys = sorted(set(payloads[0]["mean"]) & set(payloads[1]["mean"]))
diffs = {key: abs(float(payloads[0]["mean"][key]) - float(payloads[1]["mean"][key])) for key in keys}
operational_keys = {"runtime_seconds", "peak_gpu_memory_mb"}
scientific_diffs = {key: value for key, value in diffs.items() if key not in operational_keys}
scene_diffs = {}
for first, second in zip(payloads[0]["scenes"], payloads[1]["scenes"]):
    assert first["scene_id"] == second["scene_id"]
    common = set(first) & set(second) - {"scene_id", *operational_keys}
    scene_diffs[first["scene_id"]] = max(
        (abs(float(first[key]) - float(second[key])) for key in common),
        default=0.0,
    )
audit = {
    "weights": "experiments/phase3_train_20260721/phase3_evalnorm_stage2_cov050_early250_seed42_n250/model.safetensors",
    "repeat_paths": [str(path) for path in paths],
    "mean_absolute_differences": diffs,
    "max_scientific_mean_absolute_difference": max(scientific_diffs.values(), default=0.0),
    "max_scientific_per_scene_absolute_difference": max(scene_diffs.values(), default=0.0),
    "scientifically_deterministic_at_1e-6": max(scientific_diffs.values(), default=0.0) <= 1e-6 and max(scene_diffs.values(), default=0.0) <= 1e-6,
}
out = Path("reports/phase3_eval_determinism.json")
out.write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit))
PY

echo PHASE3_EVAL_DETERMINISM_AUDIT_COMPLETE
