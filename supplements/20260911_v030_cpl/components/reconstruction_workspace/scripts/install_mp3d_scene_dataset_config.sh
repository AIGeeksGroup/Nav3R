#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
DEST="${ROOT}/runtime/correctnav/data/habitat-data-0.2.5/scenes/mp3d/mp3d.scene_dataset_config.json"
URL="https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json"
EXPECTED_SHA256="b56050135d429839ca7066f335de51897d27e9741810bff8e13972fe539b0f5f"

mkdir -p "$(dirname "${DEST}")"
if [[ -f "${DEST}" ]] && [[ "$(sha256sum "${DEST}" | awk '{print $1}')" == "${EXPECTED_SHA256}" ]]; then
  printf 'MP3D scene dataset config already verified: %s\n' "${DEST}"
  exit 0
fi

temporary="${DEST}.part"
curl -fL --retry 3 --max-time 60 "${URL}" -o "${temporary}"
actual="$(sha256sum "${temporary}" | awk '{print $1}')"
if [[ "${actual}" != "${EXPECTED_SHA256}" ]]; then
  printf 'MP3D scene config SHA mismatch: expected %s, got %s\n' "${EXPECTED_SHA256}" "${actual}" >&2
  exit 2
fi
mv "${temporary}" "${DEST}"
printf 'Installed verified MP3D scene dataset config: %s\n' "${DEST}"
