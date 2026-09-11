#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

MUTABLE_RUNNER="scripts/run_phase3z_normal075_accum2_global.sh"
EXPECTED_SHA256="058d8bbd19aa50f10c4f453ee75b7719da7bef03e4240c04cea900f5e55e6e66"
printf '%s  %s\n' "${EXPECTED_SHA256}" "${MUTABLE_RUNNER}" | sha256sum --check --strict
exec bash "${MUTABLE_RUNNER}" "$@"
