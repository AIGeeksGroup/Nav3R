#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
RUNNER="scripts/run_phase3am_real_pose_raw_multiseed.sh"
EXPECTED_SHA256="5a09683c44a48ce5beb666349942517f8fd1809cbe2f0d9da86ba7bb834b460e"
ACTUAL_SHA256="$(sha256sum "${RUNNER}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "Phase3am runner hash mismatch" >&2
  exit 1
fi
exec bash "${RUNNER}"
