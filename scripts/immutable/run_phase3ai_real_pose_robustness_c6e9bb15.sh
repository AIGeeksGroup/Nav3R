#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
MUTABLE="scripts/run_phase3ai_real_pose_robustness.sh"
EXPECTED="c6e9bb15075b9738be543c50a6b686da0ffaa8fc61315d5faa9e52d316813ac8"
ACTUAL="$(sha256sum "${MUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
  echo "Phase3ai mutable runner hash mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
exec bash "${MUTABLE}" "$@"
