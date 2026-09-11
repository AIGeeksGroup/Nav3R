#!/usr/bin/env bash
set -euo pipefail

CONDA_ROOT="${CONDA_ROOT:-/home/ubuntu/miniconda3}"

echo "== environments =="
for environment in "${CONDA_ROOT}"/envs/*; do
  if [[ -x "${environment}/bin/python" ]]; then
    printf 'ENV=%s\n' "${environment}"
    timeout 3 "${environment}/bin/python" -V 2>&1 || true
    timeout 3 "${environment}/bin/python" -c '
import importlib.metadata as metadata
wanted = (
    "torch", "torchvision", "transformers", "peft", "accelerate", "av",
    "imageio", "Pillow", "decord", "habitat-sim", "habitat-lab",
    "habitat-baselines", "numpy", "opencv-python-headless",
)
for name in wanted:
    try:
        print("{}={}".format(name, metadata.version(name)))
    except metadata.PackageNotFoundError:
        pass
' || true
  fi
done

echo "== matching conda package cache entries =="
find "${CONDA_ROOT}/pkgs" -maxdepth 1 -mindepth 1 -printf '%f\n' 2>/dev/null \
  | grep -E '^(python-3\.9|pytorch-2\.1|torchvision-0\.16|habitat-sim-0\.3|transformers-4\.40|peft-0\.10|accelerate-0\.29|av-12\.0|decord-0\.6|imageio-2\.37|pillow-10\.4)' \
  | sort || true

echo "== cached wheels =="
find /home/ubuntu/.cache/pip/wheels -type f -printf '%f %s\n' 2>/dev/null \
  | sort || true

echo "== candidate recovery prefixes =="
find /home/ubuntu/miniconda3/envs /opt/data/gaomingju/Nav3R0805/runtime/conda_envs \
  -maxdepth 4 \
  -type f -path '*/bin/python3.9' -printf '%p\n' 2>/dev/null \
  | sort || true
