#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
RUNNER="scripts/run_phase3am_freeze_and_final_test.sh"
EXPECTED_SHA256="0dee549df5a49439cafe4d53ec1735c59ec76d152eb6a0ca0654dd69d166e76f"
CORE_MANIFEST="reports/provenance/phase3am_freeze_final_core.sha256"
EXPECTED_MANIFEST_SHA256="82cbff2a4c68f080f3fda0ea894f831ccd737fd44cc429c10fba1a687301ccf3"
ACTUAL_SHA256="$(sha256sum "${RUNNER}" | awk '{print $1}')"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "Phase3am freeze/final runner hash mismatch" >&2
  exit 1
fi
ACTUAL_MANIFEST_SHA256="$(sha256sum "${CORE_MANIFEST}" | awk '{print $1}')"
if [[ "${ACTUAL_MANIFEST_SHA256}" != "${EXPECTED_MANIFEST_SHA256}" ]]; then
  echo "Phase3am freeze/final core manifest hash mismatch" >&2
  exit 1
fi
sha256sum --check --strict "${CORE_MANIFEST}"
exec bash "${RUNNER}"
