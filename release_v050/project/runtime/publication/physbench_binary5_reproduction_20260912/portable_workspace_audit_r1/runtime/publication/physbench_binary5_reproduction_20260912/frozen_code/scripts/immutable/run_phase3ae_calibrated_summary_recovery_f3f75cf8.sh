#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
MUTABLE="scripts/run_phase3ae_calibrated_summary_recovery.sh"
EXPECTED="f3f75cf8da64be5335b78eff1d46c434ea43604d5b14802b83822440908a5a76"
ACTUAL="$(sha256sum "${MUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
  echo "Phase3ae recovery runner hash mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
exec bash "${MUTABLE}" "$@"
