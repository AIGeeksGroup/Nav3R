#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEST="${SONATA_SOURCE_ROOT:-${ROOT}/third_party/sonata}"
COMMIT="18c09ff8d713494f78a8213792262b910977a65d"

if [[ -d "${DEST}/.git" ]]; then
  git -C "${DEST}" fetch --all --tags
else
  git clone https://github.com/facebookresearch/sonata.git "${DEST}"
fi
git -C "${DEST}" checkout --detach "${COMMIT}"
echo "sonata_source_ready:${DEST}:${COMMIT}"

