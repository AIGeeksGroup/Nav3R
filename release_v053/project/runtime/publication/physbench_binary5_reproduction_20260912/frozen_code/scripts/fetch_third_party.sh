#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CORRECTNAV_DIR="${CORRECTNAV_DIR:-${PROJECT_ROOT}/CorrectNav/source}"
HABITAT_LAB_DIR="${HABITAT_LAB_DIR:-${PROJECT_ROOT}/runtime/sources/habitat-lab-v0.3.1/habitat-lab}"

clone_at_commit() {
  local url="$1"
  local destination="$2"
  local revision="$3"
  if [[ ! -d "${destination}/.git" ]]; then
    mkdir -p "$(dirname "${destination}")"
    git clone --filter=blob:none "${url}" "${destination}"
  fi
  git -C "${destination}" fetch --depth 1 origin "${revision}"
  git -C "${destination}" checkout --detach FETCH_HEAD
}

clone_at_commit \
  "https://github.com/owlet914/CorrectNav.git" \
  "${CORRECTNAV_DIR}" \
  "f719e7fd77dd115572b9829ff4d43956b9c75467"

if ! git -C "${CORRECTNAV_DIR}" apply --reverse --check \
  "${PROJECT_ROOT}/third_party/patches/correctnav_offline_tokenizer.patch" \
  >/dev/null 2>&1; then
  git -C "${CORRECTNAV_DIR}" apply \
    "${PROJECT_ROOT}/third_party/patches/correctnav_offline_tokenizer.patch"
fi

clone_at_commit \
  "https://github.com/facebookresearch/habitat-lab.git" \
  "${HABITAT_LAB_DIR}" \
  "v0.3.1"

printf 'CorrectNav: %s\n' "$(git -C "${CORRECTNAV_DIR}" rev-parse HEAD)"
printf 'Habitat-Lab: %s\n' "$(git -C "${HABITAT_LAB_DIR}" describe --tags --always)"

