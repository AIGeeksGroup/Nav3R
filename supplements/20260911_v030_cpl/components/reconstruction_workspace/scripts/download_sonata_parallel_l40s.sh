#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PTV3_RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
PROXY_URL="${NAV3R_DOWNLOAD_PROXY:-http://127.0.0.1:17897}"
OUTPUT="${RUNTIME_ROOT}/checkpoints/sonata.pth"
URL="https://huggingface.co/facebook/sonata/resolve/main/sonata.pth"
EXPECTED_SIZE=434008287
EXPECTED_SHA="c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
PART_COUNT="${SONATA_PART_COUNT:-8}"
PART_ROOT="${RUNTIME_ROOT}/checkpoints/sonata.parts"
ASSEMBLED="${RUNTIME_ROOT}/checkpoints/sonata.pth.assembled"

mkdir -p "${PART_ROOT}" "${RUNTIME_ROOT}/download_status"
chunk_size=$(( (EXPECTED_SIZE + PART_COUNT - 1) / PART_COUNT ))

download_part() {
  local index="$1"
  local start="$2"
  local end="$3"
  local expected=$((end - start + 1))
  local part
  part="$(printf '%s/part.%03d' "${PART_ROOT}" "${index}")"
  local piece="${part}.piece"
  while true; do
    local current=0
    [[ -f "${part}" ]] && current="$(stat -c %s "${part}")"
    if (( current == expected )); then
      echo "part=${index} complete size=${current}"
      return
    fi
    if (( current > expected )); then
      echo "part=${index} oversized current=${current} expected=${expected}" >&2
      return 1
    fi
    local range_start=$((start + current))
    : > "${piece}"
    set +e
    curl --http1.1 --proxy "${PROXY_URL}" --fail --location \
      --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
      --range "${range_start}-${end}" --output "${piece}" "${URL}"
    local curl_status=$?
    set -e
    local received="$(stat -c %s "${piece}")"
    if (( received > 0 )); then
      cat "${piece}" >> "${part}"
    fi
    : > "${piece}"
    echo "part=${index} curl_status=${curl_status} received=${received} total=$(stat -c %s "${part}")/${expected}"
    if (( received == 0 )); then
      sleep 3
    fi
  done
}

pids=()
for ((index=0; index<PART_COUNT; index++)); do
  start=$((index * chunk_size))
  end=$((start + chunk_size - 1))
  (( end >= EXPECTED_SIZE )) && end=$((EXPECTED_SIZE - 1))
  download_part "${index}" "${start}" "${end}" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "${pid}"
done

: > "${ASSEMBLED}"
for ((index=0; index<PART_COUNT; index++)); do
  part="$(printf '%s/part.%03d' "${PART_ROOT}" "${index}")"
  cat "${part}" >> "${ASSEMBLED}"
done
assembled_size="$(stat -c %s "${ASSEMBLED}")"
if (( assembled_size != EXPECTED_SIZE )); then
  echo "assembled size mismatch: ${assembled_size}" >&2
  exit 1
fi
echo "${EXPECTED_SHA}  ${ASSEMBLED}" | sha256sum -c -
mv "${ASSEMBLED}" "${OUTPUT}"
echo "${EXPECTED_SHA}  ${OUTPUT}" | sha256sum -c -
touch "${RUNTIME_ROOT}/download_status/sonata.verified"
