#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
OUTPUT_ROOT="${PTV3_RGBD_ROOT:-${PROJECT_ROOT}/runtime/ptv3/data/3dvlm_hm3d_subset}"
REVISION="7a1ea157140e4e672e529f48c4bb904eb94da63f"
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:17897}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:17897}"

mkdir -p "${OUTPUT_ROOT}/hm3d"

readarray -t RECORDS <<'EOF'
hm3d/00034-6imZUJGRUq4.tar|27678720|5143b6da837e5f6bdb20a2308273c03d7157d256db06057f405ca3ab321566a3
hm3d/00064-gQgtJ9Stk5s.tar|27934720|1cbd98423a666c9f7625cebb1567f5dbfc0e2459538dfe67633b10b71fad5f63
hm3d/00096-6HRFAUDqpTb.tar|28139520|cada10603165e321ddf204f599b8e589770ae2831530c6b9f1504b18d6448b35
hm3d/00250-U3oQjwTuMX8.tar|34600960|12b060031c8741d5db6b14ad545b1edb24734d7c9af9141f72a0b4695d9b9f69
hm3d/00255-NGyoyh91xXJ.tar|6891520|f3c93363ead94244953299b45de1f8f9c4b618124c16df09727837de8cfe2b6d
hm3d/00262-1xGrZPxG1Hz.tar|34990080|7a5c18b5b92aeb4e30e20300a1b8b102a23102d6626980d0566a2a0be27046ad
hm3d/00272-kA2nG18hCAr.tar|27719680|f7d78f18734f66e9ce44a945a6aed8af766a379688439b5fb0e70d21e98f695a
hm3d/00304-X6Pct1msZv5.tar|35297280|7ba501610eb7f9d4ae26dbd703152dd2103a31fbaf4be6f704480343034c4b7b
hm3d/00324-DoSbsoo4EAg.tar|34908160|7da2cef964a87ad27b20218b58ca0c5474b9ced9c1cb9fc720bb31d884ff8a6a
hm3d/00330-WhNyDTnd9g5.tar|28088320|e7ee2ae5e920c275a7ac5873cf79be600b958dfd8bbc2f22473ab7891364dcd4
hm3d/00538-3CBBjsNkhqW.tar|27719680|8823a2df091f44502111a8e857047046f5d0b3a8053b9b6c2fe4d1a3a3b18505
hm3d/00582-TYDavTf8oyy.tar|27330560|0362e03849d7898f0c1f2b0dbe81c9000214b4bec42462422273138924b66882
hm3d/00590-qgZhhx1MpTi.tar|13987840|6a62a4599f9ae0e1d1f2865402cd93163de858f4ea6d93f49873fd8ab3537843
hm3d/00619-R9fYpvCUkV7.tar|35051520|a2f7f5794572ea0fee30eb79350be6cded0b5ad6d8bfac999e7ca81e24556352
hm3d/00643-ggNAcMh8JPT.tar|27965440|e64218486e0964d84aceef71fc3f45c8fa9d78f015a9c2b81ab90ce09251e48c
hm3d/00732-Z2DQddYp1fn.tar|21084160|83e485b34771cf02d4cd561df359414739b9aa18b10442cbb50940ec31d60443
hm3d/00741-w8GiikYuFRk.tar|35491840|03e0309807c8ae4a16f3d709711a5c6731e88ec8cf1633149419e0112e174a0e
EOF

FILES=()
for record in "${RECORDS[@]}"; do
  IFS='|' read -r path _ _ <<<"${record}"
  FILES+=("${path}")
done

hf download helioom/3dvlm-hm3d_subset "${FILES[@]}" \
  --type dataset \
  --revision "${REVISION}" \
  --local-dir "${OUTPUT_ROOT}" \
  --max-workers "${HF_DOWNLOAD_WORKERS:-4}" \
  --quiet

for record in "${RECORDS[@]}"; do
  IFS='|' read -r path expected_size expected_sha <<<"${record}"
  local_path="${OUTPUT_ROOT}/${path}"
  actual_size="$(stat -c %s "${local_path}")"
  if [[ "${actual_size}" != "${expected_size}" ]]; then
    echo "size_mismatch path=${path} expected=${expected_size} actual=${actual_size}" >&2
    exit 1
  fi
  echo "${expected_sha}  ${local_path}" | sha256sum -c - >/dev/null
  echo "verified path=${path} bytes=${actual_size}"
done

touch "${OUTPUT_ROOT}/TRAINING_SUBSET_VERIFIED"
echo "complete scenes=${#RECORDS[@]} revision=${REVISION}"
