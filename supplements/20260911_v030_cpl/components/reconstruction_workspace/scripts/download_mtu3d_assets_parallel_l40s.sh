#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PTV3_RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
PROXY_URL="${NAV3R_DOWNLOAD_PROXY:-http://127.0.0.1:17897}"
ARCHIVE_ROOT="${RUNTIME_ROOT}/data/archives"
DATA_ROOT="${RUNTIME_ROOT}/data/extracted"
STATUS_ROOT="${RUNTIME_ROOT}/download_status"

mkdir -p "${ARCHIVE_ROOT}" "${DATA_ROOT}" "${STATUS_ROOT}"

download_parallel() {
  local name="$1"
  local url="$2"
  local expected_size="$3"
  local expected_sha="$4"
  local part_count="$5"
  local output="${ARCHIVE_ROOT}/${name}"
  local part_root="${output}.parts"
  local assembled="${output}.assembled"

  if [[ -f "${output}" ]] \
    && [[ "$(stat -c %s "${output}")" == "${expected_size}" ]] \
    && echo "${expected_sha}  ${output}" | sha256sum -c - >/dev/null 2>&1; then
    echo "verified_existing name=${name}"
    return
  fi

  # Preserve the failed single-stream artifact for diagnosis.  Fixed-range
  # parts use a separate directory and are the only bytes trusted for assembly.
  if [[ -f "${output}" && ! -d "${part_root}" ]]; then
    mv "${output}" "${output}.single_stream_failed"
  fi
  mkdir -p "${part_root}"
  local chunk_size=$(( (expected_size + part_count - 1) / part_count ))

  download_part() {
    local index="$1"
    local start=$((index * chunk_size))
    local end=$((start + chunk_size - 1))
    (( end >= expected_size )) && end=$((expected_size - 1))
    local expected=$((end - start + 1))
    local part
    part="$(printf '%s/part.%03d' "${part_root}" "${index}")"
    local piece="${part}.piece"

    while true; do
      local current=0
      [[ -f "${part}" ]] && current="$(stat -c %s "${part}")"
      if (( current == expected )); then
        echo "part_complete name=${name} part=${index} bytes=${current}"
        return
      fi
      if (( current > expected )); then
        echo "part_oversized name=${name} part=${index}" >&2
        return 1
      fi
      local range_start=$((start + current))
      : > "${piece}"
      set +e
      curl --silent --show-error --http1.1 --proxy "${PROXY_URL}" \
        --fail --location --connect-timeout 30 --speed-time 120 \
        --speed-limit 1024 --header "Accept-Encoding: identity" \
        --range "${range_start}-${end}" --output "${piece}" "${url}"
      local curl_status=$?
      set -e
      local received="$(stat -c %s "${piece}")"
      local remaining=$((expected - current))
      if (( received > remaining )); then
        echo "range_not_honored name=${name} part=${index} received=${received} remaining=${remaining}" >&2
        return 1
      fi
      if (( received > 0 )); then
        cat "${piece}" >> "${part}"
      fi
      : > "${piece}"
      echo "part_progress name=${name} part=${index} curl=${curl_status} total=$(stat -c %s "${part}")/${expected}"
      if (( received == 0 )); then sleep 3; fi
    done
  }

  local pids=()
  for ((index=0; index<part_count; index++)); do
    download_part "${index}" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "${pid}"; done

  : > "${assembled}"
  for ((index=0; index<part_count; index++)); do
    cat "$(printf '%s/part.%03d' "${part_root}" "${index}")" >> "${assembled}"
  done
  [[ "$(stat -c %s "${assembled}")" == "${expected_size}" ]]
  echo "${expected_sha}  ${assembled}" | sha256sum -c -
  mv "${assembled}" "${output}"
  touch "${STATUS_ROOT}/${name}.verified"
  echo "asset_verified name=${name} bytes=${expected_size}"
}

extract_once() {
  local archive_name="$1"
  local marker="${STATUS_ROOT}/${archive_name%.tar.gz}.extracted"
  if [[ ! -f "${marker}" ]]; then
    tar -xzf "${ARCHIVE_ROOT}/${archive_name}" -C "${DATA_ROOT}"
    touch "${marker}"
    echo "asset_extracted name=${archive_name}"
  fi
}

# The already verified benchmark archive is small and can be exposed while the
# two larger fixed-range downloads continue.
echo "6d35e16276798affe55daba41fb4d3cdcd40f78b1291e35f19d462c4e4cc4270  ${ARCHIVE_ROOT}/embodied_bench_data.tar.gz" | sha256sum -c -
extract_once embodied_bench_data.tar.gz

download_parallel \
  embodied_vle.tar.gz \
  "https://huggingface.co/datasets/bigai/MTU3D/resolve/main/embodied_vle.tar.gz?download=true" \
  1271784204 \
  1786717d4922475dafeee4881df0ea9cd5b1678e5b0b722d924c4528e51d4b36 \
  "${VLE_PART_COUNT:-8}"
extract_once embodied_vle.tar.gz

download_parallel \
  embodied_feat.tar.gz \
  "https://huggingface.co/datasets/bigai/MTU3D/resolve/main/embodied_feat.tar.gz?download=true" \
  4761085114 \
  a03030fe99a73ee6d62f83282bfe325538125f6faea0c6641f1627809de7030b \
  "${FEAT_PART_COUNT:-16}"
extract_once embodied_feat.tar.gz

echo complete > "${STATUS_ROOT}/status"
du -sh "${RUNTIME_ROOT}/data"
