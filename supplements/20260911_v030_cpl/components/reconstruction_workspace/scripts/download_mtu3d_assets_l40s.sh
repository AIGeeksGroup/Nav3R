#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PTV3_RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
PROXY_URL="${NAV3R_DOWNLOAD_PROXY:-http://127.0.0.1:17897}"
ARCHIVE_ROOT="${RUNTIME_ROOT}/data/archives"
DATA_ROOT="${RUNTIME_ROOT}/data/extracted"
CHECKPOINT_ROOT="${RUNTIME_ROOT}/checkpoints/mtu3d"

mkdir -p "${ARCHIVE_ROOT}" "${DATA_ROOT}" \
  "${CHECKPOINT_ROOT}/stage1-pretrain-all" "${RUNTIME_ROOT}/download_status"

download_verified() {
  local url="$1"
  local output="$2"
  local expected_sha="$3"
  if [[ -f "${output}" ]] && echo "${expected_sha}  ${output}" | sha256sum -c - >/dev/null 2>&1; then
    echo "verified_existing ${output}"
    return
  fi
  echo "downloading ${output}"
  curl --proxy "${PROXY_URL}" --fail --location \
    --retry 20 --retry-all-errors --retry-delay 5 \
    --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
    --continue-at - --output "${output}" "${url}"
  echo "${expected_sha}  ${output}" | sha256sum -c -
}

download_verified \
  "https://huggingface.co/bigai/MTU3D/resolve/main/stage1-pretrain-all/pytorch_model.bin?download=true" \
  "${CHECKPOINT_ROOT}/stage1-pretrain-all/pytorch_model.bin" \
  "8d064237059b673eb0d93594fcc9d1f927afa4e8bd4fbb9ec0199c87bef42de0"

download_verified \
  "https://huggingface.co/datasets/bigai/MTU3D/resolve/main/embodied_bench_data.tar.gz?download=true" \
  "${ARCHIVE_ROOT}/embodied_bench_data.tar.gz" \
  "6d35e16276798affe55daba41fb4d3cdcd40f78b1291e35f19d462c4e4cc4270"

download_verified \
  "https://huggingface.co/datasets/bigai/MTU3D/resolve/main/embodied_vle.tar.gz?download=true" \
  "${ARCHIVE_ROOT}/embodied_vle.tar.gz" \
  "1786717d4922475dafeee4881df0ea9cd5b1678e5b0b722d924c4528e51d4b36"

download_verified \
  "https://huggingface.co/datasets/bigai/MTU3D/resolve/main/embodied_feat.tar.gz?download=true" \
  "${ARCHIVE_ROOT}/embodied_feat.tar.gz" \
  "a03030fe99a73ee6d62f83282bfe325538125f6faea0c6641f1627809de7030b"

for archive in embodied_bench_data embodied_vle embodied_feat; do
  marker="${RUNTIME_ROOT}/download_status/${archive}.extracted"
  if [[ ! -f "${marker}" ]]; then
    echo "extracting ${archive}"
    tar -xzf "${ARCHIVE_ROOT}/${archive}.tar.gz" -C "${DATA_ROOT}"
    touch "${marker}"
  fi
done

sha256sum \
  "${CHECKPOINT_ROOT}/stage1-pretrain-all/pytorch_model.bin" \
  "${ARCHIVE_ROOT}/embodied_bench_data.tar.gz" \
  "${ARCHIVE_ROOT}/embodied_vle.tar.gz" \
  "${ARCHIVE_ROOT}/embodied_feat.tar.gz" \
  > "${RUNTIME_ROOT}/download_status/MTU3D_ASSETS_SHA256SUMS"

echo complete > "${RUNTIME_ROOT}/download_status/status"
du -sh "${RUNTIME_ROOT}/data" "${CHECKPOINT_ROOT}"
