#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
MUTABLE="scripts/run_phase3ae_input_camera_global_multiseed.sh"
EXPECTED="268d387bb05df35f32ddd6f1ee8ade0859ae595c4370992dffbd46635dea4dd1"
ACTUAL="$(sha256sum "${MUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
  echo "Phase3ae mutable runner hash mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
exec bash "${MUTABLE}" "$@"
