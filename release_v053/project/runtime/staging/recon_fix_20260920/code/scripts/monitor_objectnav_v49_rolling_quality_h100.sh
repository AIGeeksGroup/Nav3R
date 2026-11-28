#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
pids_file="$capture/collector_pids.txt"
next_total=60

test -s "$pids_file"
mapfile -t collector_pids <"$pids_file"
if [[ "${#collector_pids[@]}" -ne 15 ]]; then
  printf 'v49 rolling monitor expected 15 collector pids\n' >&2
  exit 2
fi

terminate_process_tree() {
  local parent="$1"
  local child
  while read -r child; do
    if [[ -n "$child" ]]; then
      terminate_process_tree "$child"
    fi
  done < <(pgrep -P "$parent" 2>/dev/null || true)
  if kill -0 "$parent" 2>/dev/null; then
    kill "$parent"
  fi
}

while true; do
  running=0
  for pid in "${collector_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      running=$((running + 1))
    fi
  done
  total=0
  minimum=999999
  for shard in $(seq 0 14); do
    files=("$capture/shard${shard}"/records_*.jsonl)
    count=0
    if [[ "${#files[@]}" -eq 1 && -s "${files[0]}" ]]; then
      count="$(wc -l <"${files[0]}")"
    fi
    total=$((total + count))
    if [[ "$count" -lt "$minimum" ]]; then
      minimum="$count"
    fi
  done
  printf '%s running=%s complete_records=%s minimum_per_shard=%s\n' \
    "$(date --iso-8601=seconds)" "$running" "$total" "$minimum"

  if [[ "$minimum" -ge 4 && "$total" -ge "$next_total" ]]; then
    summary="$capture/rolling_reconstruction_quality_${total}.json"
    gate="$capture/rolling_reconstruction_gate_latest.json"
    "$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
      --record "$capture" --output "$summary" >/dev/null
    decision="$($python - "$summary" "$gate" "$total" <<'PY'
import json, math, sys
summary_path, output_path, record_count = sys.argv[1:]
value = json.load(open(summary_path, encoding="utf-8"))
accepted = int(value["combined"]["accepted"])
attempted = int(value["combined"]["valid_update_attempts"])
if attempted < 1:
    raise SystemExit("rolling reconstruction audit has no attempts")
p = accepted / attempted
z = 1.959963984540054
denominator = 1.0 + z * z / attempted
center = p + z * z / (2.0 * attempted)
radius = z * math.sqrt(
    p * (1.0 - p) / attempted + z * z / (4.0 * attempted * attempted)
)
low = (center - radius) / denominator
high = (center + radius) / denominator
decision = "stop_fail" if high < 0.90 else "continue"
output = {
    "schema": "nav3r-v49-rolling-reconstruction-gate/v49",
    "official_hm3d_train_only": True,
    "navigation_labels_or_metrics_used": False,
    "complete_episode_records": int(record_count),
    "accepted_updates": accepted,
    "attempted_updates": attempted,
    "acceptance_rate": p,
    "wilson_ci95": {"low": low, "high": high},
    "minimum_required_acceptance": 0.90,
    "decision": decision,
}
with open(output_path, "w", encoding="utf-8") as stream:
    json.dump(output, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
print(decision)
PY
)"
    cat "$gate"
    if [[ "$decision" == "stop_fail" ]]; then
      printf 'v49 reconstruction upper confidence bound is below 90%%; stopping collectors\n' >&2
      for pid in "${collector_pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          terminate_process_tree "$pid"
        fi
      done
      exit 3
    fi
    next_total=$((next_total + 60))
  fi
  if [[ "$running" -eq 0 ]]; then
    printf 'v49 collectors complete; rolling monitor exits normally\n'
    exit 0
  fi
  sleep 60
done
