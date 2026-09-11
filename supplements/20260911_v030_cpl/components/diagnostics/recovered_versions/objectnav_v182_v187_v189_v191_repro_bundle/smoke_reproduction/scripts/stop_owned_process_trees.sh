#!/usr/bin/env bash
set -euo pipefail

# Stop only explicitly named failed-smoke controller trees. This script never
# deletes outputs and refuses roots outside the recovery smoke namespace.
test "$#" -gt 0
declare -a order=()
collect() {
  local parent="$1" child cmd
  while read -r child; do
    [[ -z "$child" ]] && continue
    collect "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
  order+=("$parent")
}

for root_pid in "$@"; do
  cmd="$(ps -p "$root_pid" -o args= 2>/dev/null || true)"
  if [[ "$cmd" != *"recovery_v182_v191_20260831/smoke_reproduction/scripts/run_objectnav_small_reproduction_h100.sh"* \
     && "$cmd" != *"recovery_v182_v191_20260831/smoke_reproduction/scripts/run_objectnav_small_reproduction_r3_h100.sh"* ]]; then
    printf 'refusing unexpected root %s: %s\n' "$root_pid" "$cmd" >&2
    exit 2
  fi
  collect "$root_pid"
done

printf 'stopping owned PIDs (leaf first): %s\n' "${order[*]}"
for pid in "${order[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
sleep 3
for pid in "${order[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
done
