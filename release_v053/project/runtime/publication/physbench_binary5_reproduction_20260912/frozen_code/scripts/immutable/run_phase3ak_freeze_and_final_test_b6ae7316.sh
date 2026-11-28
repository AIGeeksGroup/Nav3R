#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
MUTABLE="scripts/run_phase3ak_freeze_and_final_test.sh"
EXPECTED="b6ae731634f3b94d34e612be06b8f2f161ac9476b46f19866071ff1403958d83"
ACTUAL="$(sha256sum "${MUTABLE}" | awk '{print $1}')"
if [[ "${ACTUAL}" != "${EXPECTED}" ]]; then
  echo "Phase3ak freeze/final-test runner hash mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
exec bash "${MUTABLE}" "$@"
