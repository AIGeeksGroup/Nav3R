#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PTV3_RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
PROXY_URL="${NAV3R_DOWNLOAD_PROXY:-http://127.0.0.1:17897}"
OUTPUT="${RUNTIME_ROOT}/checkpoints/sonata.pth"
URL="https://huggingface.co/facebook/sonata/resolve/main/sonata.pth"
EXPECTED_SIZE=434008287
EXPECTED_SHA="c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"

mkdir -p "$(dirname "${OUTPUT}")" "${RUNTIME_ROOT}/download_status"

# Hugging Face's Xet client and a single curl --retry process both stalled on
# this proxy: curl reuses its original resume offset after an HTTP/2 reset and
# truncates progress made by the previous attempt.  Re-invoking HTTP/1.1 curl
# in an outer loop recomputes the resume byte from the actual file each time.
attempt=0
while ! echo "${EXPECTED_SHA}  ${OUTPUT}" | sha256sum -c - >/dev/null 2>&1; do
  attempt=$((attempt + 1))
  current_size=0
  if [[ -f "${OUTPUT}" ]]; then
    current_size="$(stat -c %s "${OUTPUT}")"
  fi
  if (( current_size > EXPECTED_SIZE )); then
    echo "invalid_size current=${current_size} expected=${EXPECTED_SIZE}" >&2
    exit 1
  fi
  echo "attempt=${attempt} resume_byte=${current_size}"
  set +e
  curl --http1.1 --proxy "${PROXY_URL}" --fail --location \
    --connect-timeout 30 --speed-time 120 --speed-limit 1024 \
    --continue-at - --output "${OUTPUT}" "${URL}"
  curl_status=$?
  set -e
  new_size="$(stat -c %s "${OUTPUT}")"
  echo "attempt=${attempt} curl_status=${curl_status} size=${new_size}"
  if (( new_size == current_size )) && (( curl_status != 0 )); then
    sleep 5
  fi
done

actual_size="$(stat -c %s "${OUTPUT}")"
if (( actual_size != EXPECTED_SIZE )); then
  echo "sha256 matched but size did not: ${actual_size}" >&2
  exit 1
fi
echo "${EXPECTED_SHA}  ${OUTPUT}" | sha256sum -c -
touch "${RUNTIME_ROOT}/download_status/sonata.verified"
