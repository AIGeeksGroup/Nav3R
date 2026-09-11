#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
MUTABLE="scripts/run_phase3ac_relative_input_pose_oracle.sh"
EXPECTED="64a938d0f31772bc62e0b91aba027494f831a0a37c3a7e6ea32b93dcd1b2cde6"
ACTUAL="$(sha256sum "${MUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
  echo "Phase3ac mutable runner hash mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
exec bash "${MUTABLE}" "$@"
