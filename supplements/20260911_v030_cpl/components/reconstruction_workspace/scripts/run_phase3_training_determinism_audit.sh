#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3_DETERMINISM_SEED:-42}"
STEPS="${PHASE3_DETERMINISM_STEPS:-50}"
PREFIX="${PHASE3_DETERMINISM_PREFIX:-determinism_audit}"
COMMON_ENV=(
  PHASE3_STEPS="${STEPS}"
  PHASE3_COVERAGE_WEIGHT=0.15
  PHASE3_COVERAGE_NORMALIZATION=origin_scale
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0
  PHASE3_DETERMINISTIC=true
  CUBLAS_WORKSPACE_CONFIG=:4096:8
)

for repeat in a b; do
  variant="${PREFIX}_${repeat}"
  env "${COMMON_ENV[@]}" PHASE3_VARIANT="${variant}" \
    bash scripts/run_phase3_optimization.sh train-long "${SEED}"
  env "${COMMON_ENV[@]}" PHASE3_VARIANT="${variant}" \
    bash scripts/run_phase3_optimization.sh export "${SEED}"
done

PHASE3_AUDIT_SEED="${SEED}" PHASE3_AUDIT_STEPS="${STEPS}" \
PHASE3_AUDIT_PREFIX="${PREFIX}" .venv/bin/python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

seed = os.environ["PHASE3_AUDIT_SEED"]
steps = os.environ["PHASE3_AUDIT_STEPS"]
prefix = os.environ["PHASE3_AUDIT_PREFIX"]
root = Path("experiments/phase3_train_20260721")
paths = [
    root / f"phase3_{prefix}_{repeat}_seed{seed}_n{steps}/model.safetensors"
    for repeat in ("a", "b")
]
states = [load_file(str(path), device="cpu") for path in paths]
if states[0].keys() != states[1].keys():
    raise RuntimeError("Exported state dictionaries contain different keys")

per_tensor_max_abs = {}
exact = True
for key in states[0]:
    first, second = states[0][key], states[1][key]
    if not torch.equal(first, second):
        exact = False
        per_tensor_max_abs[key] = float((first.float() - second.float()).abs().max())

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

audit = {
    "seed": int(seed),
    "steps": int(steps),
    "deterministic_algorithms": True,
    "cublas_workspace_config": ":4096:8",
    "weights": [str(path) for path in paths],
    "sha256": [sha256(path) for path in paths],
    "tensor_values_exactly_equal": exact,
    "different_tensor_count": len(per_tensor_max_abs),
    "max_absolute_tensor_difference": max(per_tensor_max_abs.values(), default=0.0),
    "largest_differences": dict(
        sorted(per_tensor_max_abs.items(), key=lambda item: item[1], reverse=True)[:20]
    ),
}
out = Path("reports/phase3_training_determinism.json")
out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(audit))
if not exact:
    raise SystemExit(2)
PY

echo PHASE3_TRAINING_DETERMINISM_AUDIT_COMPLETE
