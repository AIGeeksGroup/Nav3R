#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}"
PYTHON="${ENV_ROOT}/bin/python"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
STATUS="${STATUS_ROOT}/correctnav_fis_python_setup.json"
LOCK="${STATUS_ROOT}/correctnav_fis_python_setup.lock"
LOG="${STATUS_ROOT}/correctnav_fis_python_setup.log"
HABITAT_STATUS="${STATUS_ROOT}/correctnav_habitat_lab_setup.json"

mkdir -p "${STATUS_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "CorrectNav FIS Python setup already running" >&2; exit 3; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-python-setup/v1",
    "status": sys.argv[2],
    "message": sys.argv[3],
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'write_status failed "dependency setup failed; inspect log"' ERR

if [[ ! -f "${HABITAT_STATUS}" ]] || ! grep -q '"status": "complete"' "${HABITAT_STATUS}"; then
  echo "Habitat-Lab setup must complete first" >&2
  exit 2
fi
write_status running "installing the minimal public CorrectNav/FIS runtime"

# Do not install CorrectNav's exported full requirements file: it contains
# private ByteDance packages. These are the public packages used by inference,
# cached-feature LoRA training and video evaluation.
"${PYTHON}" -m pip install --no-input \
  'torch==2.1.2' 'torchvision==0.16.2' \
  'transformers==4.40.0' 'accelerate==0.29.3' 'peft==0.10.0' \
  'safetensors==0.4.3' 'sentencepiece==0.1.99' 'decord==0.6.0' \
  'einops==0.6.1' 'einops-exts==0.0.4' 'timm==0.9.16' \
  'imageio==2.37.0' 'imageio-ffmpeg==0.6.0' 'av==12.0.0' 'opencv-python-headless==4.9.0.80' \
  'numpy==1.26.4' 'Pillow==10.4.0' 'PyYAML==6.0.1' 'requests==2.31.0' \
  'pytest==8.3.5'

write_status running "verifying CorrectNav, Habitat, LoRA and FIS imports"
PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${PYTHONPATH:-}" "${PYTHON}" - "${STATUS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path

import accelerate
import av
import habitat
import habitat_sim
import imageio
import peft
import torch
import transformers
from CorrectNav.model.language_model.llava_qwen import LlavaQwenForCausalLM
from nav3r_fis.model import CorrectNavFISAdapter, CorrectNavFISTrainingWrapper

target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-python-setup/v1",
    "status": "complete",
    "message": "CorrectNav FIS training and Habitat evaluation imports passed",
    "versions": {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "av": av.__version__,
        "habitat_sim": getattr(habitat_sim, "__version__", "unknown"),
        "imageio": imageio.__version__,
    },
    "correctnav_class": LlavaQwenForCausalLM.__module__,
    "fis_adapter_class": CorrectNavFISAdapter.__module__,
    "fis_training_wrapper_class": CorrectNavFISTrainingWrapper.__module__,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
print(json.dumps(payload, indent=2))
PY
