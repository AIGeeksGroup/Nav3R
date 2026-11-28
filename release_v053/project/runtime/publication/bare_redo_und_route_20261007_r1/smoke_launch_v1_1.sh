#!/usr/bin/env bash
# One 64-step smoke of the v1.1 UND route (index 0) on ONE of GPUs 4/6/7, only if that card has >= 14 GiB free right now.
set -euo pipefail
K="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$K/../.." && pwd)"
PY="$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
best=""; bestfree=0
while IFS=, read -r idx free; do
  idx="${idx// /}"; free="${free// /}"
  case "$idx" in 4|6|7) ;; *) continue ;; esac
  if [ "$free" -gt "$bestfree" ]; then best="$idx"; bestfree="$free"; fi
done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
echo "best GPU among 4/6/7: ${best:-none} free=${bestfree} MiB"
if [ -z "$best" ] || [ "$bestfree" -lt 14336 ]; then echo "NOT LAUNCHED: no card with >= 14 GiB free"; exit 3; fi
if pgrep -u "$(id -un)" -f "run_und_capture_v1_1.py smoke" >/dev/null; then echo "NOT LAUNCHED: a v1.1 smoke is already running"; exit 4; fi
TAG="smoke64_v1_1_g${best}_$(date +%s)"
cd "$K"
(setsid nohup env PYTHONDONTWRITEBYTECODE=1 "$PY" run_und_capture_v1_1.py smoke --arm und_route --gpu "$best" --indices 0 --kind smoke64 --tag "$TAG" \
   > "$K/${TAG}.log" 2>&1 < /dev/null &)
echo "launched $TAG on GPU $best"
